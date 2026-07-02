import cv2
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================================
# MiDaS DEPTH
# ================================
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()
device = torch.device("cpu")
midas.to(device)

transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

# ================================
# MEDIAPIPE POSE
# ================================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.6,
                    min_tracking_confidence=0.5)

# ================================
# VIDEO
# ================================
cap = cv2.VideoCapture("input/devin_gp_video2.mp4")

out = cv2.VideoWriter(
    "output/final_output.mp4",
    cv2.VideoWriter_fourcc(*'mp4v'),
    20.0,
    (400, 400)
)

# ================================
# DEPTH
# ================================
def get_depth(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img).to(device)

    with torch.no_grad():
        pred = midas(input_batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False
        ).squeeze()

    depth = pred.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth.astype(np.float64)   # FIXED dtype

# ================================
# LANDMARKS
# ================================
def get_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if not res.pose_landmarks:
        return None

    lm = res.pose_landmarks.landmark
    h, w, _ = frame.shape

    idx = {
        "nose": 0,
        "ls": 11, "rs": 12,
        "le": 13, "re": 14,
        "lw": 15, "rw": 16,
        "lh": 23, "rh": 24
    }

    pts = {}
    for k, i in idx.items():
        x = int(lm[i].x * w)
        y = int(lm[i].y * h)
        x = np.clip(x, 0, w-1)
        y = np.clip(y, 0, h-1)
        pts[k] = (x, y)

    return pts

# ================================
# 2D → 3D
# ================================
def get_3d(pts2d, depth):
    h, w = depth.shape
    pts3d = {}

    for k, (x, y) in pts2d.items():
        z = depth[y, x]

        X = (x - w/2)/(w/2)
        Y = (h/2 - y)/(h/2)
        Z = (1 - z)*2

        pts3d[k] = np.array([X, Y, Z], dtype=np.float64)

    origin = (pts3d["lh"] + pts3d["rh"]) / 2
    for k in pts3d:
        pts3d[k] = pts3d[k] - origin

    return pts3d

# ================================
# ANALYTICAL IK
# ================================
def analytical_ik(target, L1=0.4, L2=0.4):
    x, y, z = target

    r = np.sqrt(x**2 + y**2)
    d = np.sqrt(r**2 + z**2)
    d = np.clip(d, 1e-6, L1 + L2 - 1e-6)

    cos_t2 = (d**2 - L1**2 - L2**2)/(2*L1*L2)
    t2 = np.arccos(np.clip(cos_t2, -1, 1))

    t1 = np.arctan2(z, r) - np.arctan2(
        L2*np.sin(t2),
        L1 + L2*np.cos(t2)
    )

    t0 = np.arctan2(y, x)

    return t0, t1, t2

# ================================
# FORWARD KINEMATICS
# ================================
def fk(t0, t1, t2, L1=0.4, L2=0.4):
    shoulder = np.array([0.0, 0.0, 0.0])

    elbow = np.array([
        L1*np.cos(t0)*np.cos(t1),
        L1*np.sin(t0)*np.cos(t1),
        L1*np.sin(t1)
    ])

    wrist = elbow + np.array([
        L2*np.cos(t0)*np.cos(t1+t2),
        L2*np.sin(t0)*np.cos(t1+t2),
        L2*np.sin(t1+t2)
    ])

    return shoulder, elbow, wrist

# ================================
# PLOT
# ================================
def plot_body(pts, left_arm, right_arm):
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111, projection='3d')

    def p(k): return pts[k]

    # torso
    ax.plot([p("ls")[0], p("rs")[0]],
            [p("ls")[1], p("rs")[1]],
            [p("ls")[2], p("rs")[2]], 'g-', linewidth=3)

    ax.plot([p("lh")[0], p("rh")[0]],
            [p("lh")[1], p("rh")[1]],
            [p("lh")[2], p("rh")[2]], 'g-', linewidth=3)

    ax.plot([p("ls")[0], p("lh")[0]],
            [p("ls")[1], p("lh")[1]],
            [p("ls")[2], p("lh")[2]], 'g-', linewidth=2)

    ax.plot([p("rs")[0], p("rh")[0]],
            [p("rs")[1], p("rh")[1]],
            [p("rs")[2], p("rh")[2]], 'g-', linewidth=2)

    # head
    mid_sh = (p("ls") + p("rs")) / 2
    ax.plot([p("nose")[0], mid_sh[0]],
            [p("nose")[1], mid_sh[1]],
            [p("nose")[2], mid_sh[2]], 'k-', linewidth=2)

    # arms
    ax.plot(left_arm[:,0], left_arm[:,1], left_arm[:,2], 'r-', linewidth=3)
    ax.plot(right_arm[:,0], right_arm[:,1], right_arm[:,2], 'b-', linewidth=3)

    ax.set_xlim([-1,1])
    ax.set_ylim([-1,1])
    ax.set_zlim([-1,1])
    ax.view_init(20, -70)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    w,h = fig.canvas.get_width_height()
    buf = buf.reshape((h,w,4))
    img = buf[:,:,1:4]

    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ================================
# MAIN LOOP
# ================================
prev_l = None
prev_r = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (480,360))

    depth = get_depth(frame)
    pts2d = get_landmarks(frame)

    if pts2d is None:
        continue

    # DEPTH PRINT
    print(
        f"Nose:{depth[pts2d['nose'][1], pts2d['nose'][0]]:.3f} | "
        f"LW:{depth[pts2d['lw'][1], pts2d['lw'][0]]:.3f} | "
        f"RW:{depth[pts2d['rw'][1], pts2d['rw'][0]]:.3f}"
    )

    pts3d = get_3d(pts2d, depth)

    # LEFT ARM
    target_l = pts3d["lw"] - pts3d["ls"]
    if prev_l is not None:
        target_l = 0.7*prev_l + 0.3*target_l
    prev_l = target_l.copy()

    target_l = target_l/(np.linalg.norm(target_l)+1e-6)*0.6
    tl0, tl1, tl2 = analytical_ik(target_l)

    sl, el, wl = fk(tl0, tl1, tl2)
    sl = sl + pts3d["ls"]
    el = el + pts3d["ls"]
    wl = wl + pts3d["ls"]

    # RIGHT ARM
    target_r = pts3d["rw"] - pts3d["rs"]
    if prev_r is not None:
        target_r = 0.7*prev_r + 0.3*target_r
    prev_r = target_r.copy()

    target_r = target_r/(np.linalg.norm(target_r)+1e-6)*0.6
    tr0, tr1, tr2 = analytical_ik(target_r)

    sr, er, wr = fk(tr0, tr1, tr2)
    sr = sr + pts3d["rs"]
    er = er + pts3d["rs"]
    wr = wr + pts3d["rs"]

    print(f"L-Elbow:{np.degrees(tl2):.2f} | R-Elbow:{np.degrees(tr2):.2f}")

    left_arm = np.array([sl, el, wl])
    right_arm = np.array([sr, er, wr])

    img = plot_body(pts3d, left_arm, right_arm)
    img = cv2.resize(img, (400,400))
    out.write(img)

cap.release()
out.release()
pose.close()

print("✅ DONE → final_output.mp4")