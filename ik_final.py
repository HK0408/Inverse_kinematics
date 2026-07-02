import cv2
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
import io, math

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
    "output/final_output1.mp4",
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
# VISUALIZATION  (from ik3.py — two-panel 3D panel)
# ================================

# Colours matching ik3.py exactly
COL_LEFT_RGB  = (0.00, 0.31, 0.86)   # blue  — left  arm
COL_RIGHT_RGB = (0.00, 0.78, 0.20)   # green — right arm
COL_BODY_RGB  = (0.55, 0.55, 0.55)   # grey  — torso / neck / head
TRAIL_LEN     = 60
NECK_H        = 0.12
HEAD_H        = 0.25


def _bone_3d(ax, a, b, col, lw=2.0):
    """
    Draw one bone segment in 3D.
    Axis mapping from ik3.py:  X→X,  Z→Y-axis,  Y→Z-axis  (Y-up world)
    """
    ax.plot([a[0], b[0]],
            [a[2], b[2]],
            [a[1], b[1]],
            color=col, linewidth=lw)


def _dot_3d(ax, pt, col, sz=30):
    ax.scatter([pt[0]], [pt[2]], [pt[1]], c=[col], s=sz, zorder=5)


def render_3d_panel(pts3d, left_arm, right_arm,
                    trail_L, trail_R,
                    pw, ph):
    """
    Two-panel 3D visualization from ik3.py applied to ik5.py skeleton data.

    pts3d     : dict from get_3d()  — hip-centred body points
    left_arm  : np.ndarray (3,3) — [shoulder, elbow, wrist] left  (hip-centred)
    right_arm : np.ndarray (3,3) — [shoulder, elbow, wrist] right (hip-centred)
    trail_L/R : list of np.ndarray(3,) — wrist history
    pw, ph    : panel pixel width / height
    """
    DPI = 100
    fig = plt.figure(figsize=(pw / DPI, ph / DPI),
                     dpi=DPI, facecolor="white")
    gs  = GridSpec(2, 1, figure=fig,
                   hspace=0.42, top=0.97, bottom=0.04,
                   left=0.06,  right=0.97)

    # Scene centre from wrist positions
    all_wrists = []
    if len(trail_L): all_wrists.extend(trail_L[-1:])
    if len(trail_R): all_wrists.extend(trail_R[-1:])
    if not all_wrists:
        all_wrists = [left_arm[2], right_arm[2]]
    center = np.mean(all_wrists, axis=0)
    cx, cy, cz = center

    # ── TOP PANEL: wrist trail scatter + current skeleton ────────────────────
    ax1 = fig.add_subplot(gs[0], projection="3d")
    ax1.set_facecolor("white")

    # Trail scatter
    for trail, col in [(trail_L, COL_LEFT_RGB), (trail_R, COL_RIGHT_RGB)]:
        if trail:
            pts = np.array(trail)
            ax1.scatter(pts[:, 0], pts[:, 2], pts[:, 1],
                        c=[col], s=10, alpha=0.45, zorder=1)

    # Current arms on top panel
    for arm, col in [(left_arm, COL_LEFT_RGB), (right_arm, COL_RIGHT_RGB)]:
        sl, el, wl = arm[0], arm[1], arm[2]
        _bone_3d(ax1, sl, el, col, 2.5)
        _bone_3d(ax1, el, wl, col, 2.5)
        for pt, sz in [(sl, 38), (el, 32), (wl, 26)]:
            _dot_3d(ax1, pt, col, sz)

    ax1.set_xlabel("X", fontsize=7, labelpad=1)
    ax1.set_ylabel("Z", fontsize=7, labelpad=1)
    ax1.set_zlabel("Y", fontsize=7, labelpad=1)
    ax1.tick_params(labelsize=6)
    ax1.set_title("Trail + Arms", fontsize=7, pad=2)
    H1 = 0.60
    ax1.set_xlim(cx - H1, cx + H1)
    ax1.set_ylim(cz - H1, cz + H1)
    ax1.set_zlim(cy - H1, cy + H1)
    ax1.view_init(elev=30, azim=-55)

    # ── BOTTOM PANEL: full body skeleton ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], projection="3d")
    ax2.set_facecolor("white")

    def p(k): return pts3d[k]

    # Torso bones (grey)
    _bone_3d(ax2, p("ls"), p("rs"), COL_BODY_RGB, 2.5)   # shoulder bar
    _bone_3d(ax2, p("lh"), p("rh"), COL_BODY_RGB, 2.5)   # hip bar
    _bone_3d(ax2, p("ls"), p("lh"), COL_BODY_RGB, 2.0)   # left side
    _bone_3d(ax2, p("rs"), p("rh"), COL_BODY_RGB, 2.0)   # right side

    # Neck + head
    mid_sh = (p("ls") + p("rs")) / 2.0
    neck   = mid_sh + np.array([0.0, NECK_H, 0.0])
    head   = neck   + np.array([0.0, HEAD_H, 0.0])
    _bone_3d(ax2, mid_sh, neck, COL_BODY_RGB, 2.0)
    _bone_3d(ax2, neck,   head, COL_BODY_RGB, 2.0)
    _dot_3d(ax2, head, COL_BODY_RGB, 60)

    # Arms (IK-solved)
    for arm, col in [(left_arm, COL_LEFT_RGB), (right_arm, COL_RIGHT_RGB)]:
        sl, el, wl = arm[0], arm[1], arm[2]
        _bone_3d(ax2, sl, el, col, 2.8)
        _bone_3d(ax2, el, wl, col, 2.8)
        for pt, sz in [(sl, 38), (el, 32), (wl, 26)]:
            _dot_3d(ax2, pt, col, sz)

    # Torso joint dots
    for pt, col in [(p("ls"), COL_LEFT_RGB),  (p("rs"), COL_RIGHT_RGB),
                    (p("lh"), COL_LEFT_RGB),   (p("rh"), COL_RIGHT_RGB)]:
        _dot_3d(ax2, pt, col, 28)

    ax2.set_xlabel("X", fontsize=7, labelpad=1)
    ax2.set_ylabel("Z", fontsize=7, labelpad=1)
    ax2.set_zlabel("Y", fontsize=7, labelpad=1)
    ax2.tick_params(labelsize=6)
    ax2.set_title("Full Body Skeleton", fontsize=7, pad=2)

    # Auto-scale around all body points
    all_body = [p(k) for k in ("ls","rs","lh","rh","nose")] + \
               [left_arm[0], left_arm[1], left_arm[2],
                right_arm[0], right_arm[1], right_arm[2],
                neck, head]
    all_body = np.array(all_body)
    bc = all_body.mean(axis=0)
    H2 = max(float(np.abs(all_body - bc).max()) + 0.15, 0.5)
    ax2.set_xlim(bc[0] - H2, bc[0] + H2)
    ax2.set_ylim(bc[2] - H2, bc[2] + H2)   # Z→Y axis
    ax2.set_zlim(bc[1] - H2, bc[1] + H2)   # Y→Z axis
    ax2.view_init(elev=22, azim=-65)

    # Render via BytesIO (ik3.py method — avoids ARGB reshape issues)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8),
                       cv2.IMREAD_COLOR)
    return cv2.resize(img, (pw, ph))

# ================================
# MAIN LOOP
# ================================
prev_l = None
prev_r = None
trail_L = []
trail_R = []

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

    left_arm  = np.array([sl, el, wl])
    right_arm = np.array([sr, er, wr])

    # Update wrist trails
    trail_L.append(wl.copy())
    trail_R.append(wr.copy())
    if len(trail_L) > TRAIL_LEN: trail_L.pop(0)
    if len(trail_R) > TRAIL_LEN: trail_R.pop(0)

    # Render two-panel 3D visualization (ik3.py style)
    img = render_3d_panel(pts3d, left_arm, right_arm,
                          trail_L, trail_R,
                          pw=400, ph=400)
    out.write(img)

cap.release()
out.release()
pose.close()

print("✅ DONE → final_output.mp4")