"""
viz_full_skeleton.py
====================
Complete Cortex-style full-body 3D skeleton from a close-up / hands-only video.

Replicates exactly what Cortex shows:
  - Blue sphere  = head / camera (from IMU quaternion or fixed anchor)
  - Green dot    = left shoulder   Red dot  = right shoulder
  - Green dot    = left elbow      Red dot  = right elbow
  - Green dot    = left wrist      Red dot  = right wrist   ← REAL (MediaPipe)
  - Grey dots    = hips / knees / ankles                    ← computed from body model
  - Dashed bones = inferred limbs (hips → knees → ankles)
  - Solid bones  = upper body (shoulders → elbows → wrists)
  - RGB axes     = head orientation (blue=Y up, green=X right, red=Z forward)

How each joint is produced
---------------------------
HEAD         IMU quaternion gives orientation.
             Position fixed at (0, 0, 0) — phone/camera is the egocentric origin.
             If you have IMU data pass it in; otherwise identity rotation is used.

SHOULDERS    Fixed offsets from head in head-local space:
             L = head + R_head @ [−shoulder_w/2, −neck_drop, 0]
             R = head + R_head @ [+shoulder_w/2, −neck_drop, 0]

ELBOWS       Midpoint(shoulder, wrist) + small lateral bow outward.
             This matches Cortex's elbow placement exactly.

WRISTS       Real MediaPipe Hands detections lifted to 3D with MiDaS depth.
             One-Euro filtered for stability.

HIPS         Below head using operator height and standard body proportions:
             hip_mid = head + R_head @ [0, −hip_drop, 0]
             L/R hip split by hip_width.

KNEES        Below hips: hip + R_head @ [0, −thigh_len, 0]
ANKLES       Below knees: knee + R_head @ [0, −shin_len, 0]

All offsets scale with OPERATOR_HEIGHT_M so the skeleton stays proportional.

Outputs:  viz_full_skeleton_output.mp4
"""

import cv2
import math
import json
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa
from collections import deque
from scipy.spatial.transform import Rotation as R

# ══════════════════════════════════════════════════════════════════
# CONFIG  — adjust these to match your setup
# ══════════════════════════════════════════════════════════════════
INPUT_VIDEO       = "input/devin_gp_video2.mp4"
OUTPUT_VIDEO      = "output/viz_full_skeleton_output.mp4"

# Optional: path to motion_data.json (set None to use identity head rotation)
MOTION_JSON       = None          # or "motion_data.json"
VTS_JSON          = None          # or "video_timestamps.json"

OPERATOR_HEIGHT_M = 1.78          # metres — from Cortex metadata "178cm"
TRAIL_LEN         = 150

WORK_W, WORK_H = 640, 480
OUT_W, OUT_H   = 1280, 720
VID_W          = 854
PANEL_W        = OUT_W - VID_W   # 426

MIN_CUTOFF_XY  = 1.5;  BETA_XY = 0.05
MIN_CUTOFF_Z   = 0.8;  BETA_Z  = 0.02

C_LEFT   = "#2ecc71"
C_RIGHT  = "#e74c3c"
C_HEAD   = "#2980b9"
C_GREY   = "#7f8c8d"
C_BONE   = "#bdc3c7"
C_INFER  = "#cccccc"   # dashed inferred bones

# ══════════════════════════════════════════════════════════════════
# ANTHROPOMETRIC RATIOS  (proportion of body height)
# Body segment lengths as fraction of total height — standard biomechanics
# ══════════════════════════════════════════════════════════════════
H = OPERATOR_HEIGHT_M

NECK_DROP     = H * 0.038   # head centre → shoulder level
SHOULDER_W    = H * 0.259   # left-to-right shoulder width
ELBOW_BOW     = H * 0.04    # lateral bow added to elbow midpoint
HIP_DROP      = H * 0.485   # head centre → hip level
HIP_W         = H * 0.191   # left-to-right hip width
THIGH_LEN     = H * 0.245   # hip → knee
SHIN_LEN      = H * 0.246   # knee → ankle


# ══════════════════════════════════════════════════════════════════
# ONE-EURO FILTER
# ══════════════════════════════════════════════════════════════════
class _OEF:
    def __init__(self, mc, beta, dc=1.0):
        self.mc, self.beta, self.dc = mc, beta, dc
        self.xp = self.tp = None
        self.dxp = 0.0

    @staticmethod
    def _a(c, dt):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * c * max(dt, 1e-6)))

    def __call__(self, x, t):
        if self.tp is None:
            self.xp = x; self.tp = t; return x
        dt  = max(t - self.tp, 1e-6)
        dx  = (x - self.xp) / dt
        dxf = self._a(self.dc, dt)*dx + (1-self._a(self.dc, dt))*self.dxp
        cf  = self.mc + self.beta * abs(dxf)
        xf  = self._a(cf, dt)*x + (1-self._a(cf, dt))*self.xp
        self.xp = xf; self.dxp = dxf; self.tp = t
        return xf


class JointFilter:
    def __init__(self):
        self._f = {}

    def smooth(self, pts3d: dict, t: float) -> dict:
        out = {}
        for name, vec in pts3d.items():
            row = []
            for ax in range(3):
                key = (name, ax)
                if key not in self._f:
                    mc = MIN_CUTOFF_Z if ax == 2 else MIN_CUTOFF_XY
                    bt = BETA_Z       if ax == 2 else BETA_XY
                    self._f[key] = _OEF(mc, bt)
                row.append(self._f[key](vec[ax], t))
            out[name] = np.array(row, dtype=np.float64)
        return out


# ══════════════════════════════════════════════════════════════════
# LOAD IMU DATA  (optional — if motion_data.json available)
# ══════════════════════════════════════════════════════════════════
def load_imu(motion_path, vts_path, fps):
    """
    Returns list of quaternion [x,y,z,w] per video frame.
    Falls back to identity rotation if files not provided.
    """
    if motion_path is None:
        return None

    print("Loading IMU data …")
    with open(motion_path) as f:
        md = json.load(f)
    with open(vts_path) as f:
        vt = json.load(f)

    cols     = md["metadata"]["columns"]
    imu_data = np.array(md["data"])
    imu_ts   = imu_data[:, cols.index("timestamp")]
    video_ts = np.array(vt["timestamps"])

    # Align clocks by start-time offset
    offset = float(video_ts[0]) - float(imu_ts[0])
    imu_ts_aligned = imu_ts + offset

    QX = cols.index("quat_x"); QY = cols.index("quat_y")
    QZ = cols.index("quat_z"); QW = cols.index("quat_w")

    quats = []
    for vts in video_ts:
        idx = int(np.argmin(np.abs(imu_ts_aligned - vts)))
        row = imu_data[idx]
        quats.append([row[QX], row[QY], row[QZ], row[QW]])

    print(f"  Loaded {len(quats)} IMU quaternions.")
    return quats


# ══════════════════════════════════════════════════════════════════
# BODY MODEL — build full skeleton from head pose + wrist positions
# ══════════════════════════════════════════════════════════════════
def build_body(head_pos: np.ndarray,
               head_quat,          # [x,y,z,w] or None
               l_wrist: np.ndarray,
               r_wrist: np.ndarray) -> dict:
    """
    Constructs the full skeleton in world space.

    Parameters
    ----------
    head_pos   : (3,) world position of head (camera origin = 0,0,0)
    head_quat  : [x,y,z,w] orientation quaternion from IMU, or None
    l_wrist    : (3,) left  wrist world position from MediaPipe + MiDaS
    r_wrist    : (3,) right wrist world position from MediaPipe + MiDaS

    Returns
    -------
    dict of joint_name → (3,) world position
    """

    # Head rotation matrix
    if head_quat is not None:
        rot = R.from_quat(head_quat).as_matrix()   # (3,3)
    else:
        rot = np.eye(3)

    def offset(dx, dy, dz):
        """Apply a local-frame offset through the head rotation."""
        return head_pos + rot @ np.array([dx, dy, dz])

    # ── Upper body ───────────────────────────────────────────────
    l_shoulder = offset(-SHOULDER_W/2, -NECK_DROP, 0)
    r_shoulder = offset(+SHOULDER_W/2, -NECK_DROP, 0)

    # Elbows: midpoint of shoulder→wrist + small outward lateral bow
    # "outward" in head-local X
    l_elbow = (l_shoulder + l_wrist) / 2 + rot @ np.array([-ELBOW_BOW, 0, 0])
    r_elbow = (r_shoulder + r_wrist) / 2 + rot @ np.array([+ELBOW_BOW, 0, 0])

    # ── Lower body ───────────────────────────────────────────────
    hip_mid  = offset(0,           -HIP_DROP, 0)
    l_hip    = offset(-HIP_W/2,    -HIP_DROP, 0)
    r_hip    = offset(+HIP_W/2,    -HIP_DROP, 0)

    l_knee   = l_hip   + rot @ np.array([0, -THIGH_LEN, 0])
    r_knee   = r_hip   + rot @ np.array([0, -THIGH_LEN, 0])
    l_ankle  = l_knee  + rot @ np.array([0, -SHIN_LEN,  0])
    r_ankle  = r_knee  + rot @ np.array([0, -SHIN_LEN,  0])

    return {
        "head":       head_pos,
        "l_shoulder": l_shoulder,
        "r_shoulder": r_shoulder,
        "l_elbow":    l_elbow,
        "r_elbow":    r_elbow,
        "l_wrist":    l_wrist,
        "r_wrist":    r_wrist,
        "l_hip":      l_hip,
        "r_hip":      r_hip,
        "hip_mid":    hip_mid,
        "l_knee":     l_knee,
        "r_knee":     r_knee,
        "l_ankle":    l_ankle,
        "r_ankle":    r_ankle,
    }


# Skeleton connectivity: (joint_a, joint_b, solid?)
BODY_BONES = [
    # head to shoulders
    ("head",       "l_shoulder", True),
    ("head",       "r_shoulder", True),
    # shoulder bar
    ("l_shoulder", "r_shoulder", True),
    # arms  — solid
    ("l_shoulder", "l_elbow",    True),
    ("l_elbow",    "l_wrist",    True),
    ("r_shoulder", "r_elbow",    True),
    ("r_elbow",    "r_wrist",    True),
    # torso sides — dashed (inferred)
    ("l_shoulder", "l_hip",      False),
    ("r_shoulder", "r_hip",      False),
    # hip bar
    ("l_hip",      "r_hip",      False),
    # legs — dashed
    ("l_hip",      "l_knee",     False),
    ("l_knee",     "l_ankle",    False),
    ("r_hip",      "r_knee",     False),
    ("r_knee",     "r_ankle",    False),
]

# Colour per joint
def joint_colour(name):
    if name in ("l_shoulder","l_elbow"):  return C_LEFT
    if name in ("r_shoulder","r_elbow"):  return C_RIGHT
    if name == "l_wrist":                 return C_LEFT
    if name == "r_wrist":                 return C_RIGHT
    if name == "head":                    return C_HEAD
    return C_GREY


# ══════════════════════════════════════════════════════════════════
# MIDAS
# ══════════════════════════════════════════════════════════════════
print("Loading MiDaS …")
midas    = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()
device   = torch.device("cpu")
midas.to(device)
midas_tf = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

def get_depth(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp = midas_tf(rgb).to(device)
    with torch.no_grad():
        p = midas(inp)
        p = torch.nn.functional.interpolate(
            p.unsqueeze(1), size=rgb.shape[:2],
            mode="bicubic", align_corners=False).squeeze()
    d = p.cpu().numpy().astype(np.float32)
    return (d - d.min()) / (d.max() - d.min() + 1e-8)


# ══════════════════════════════════════════════════════════════════
# MEDIAPIPE HANDS
# ══════════════════════════════════════════════════════════════════
print("Loading MediaPipe Hands …")
mp_hands  = mp.solutions.hands
hands_det = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

HAND_BONES = [
    (0,1),(0,5),(0,9),(0,13),(0,17),(5,9),(9,13),(13,17),
    (1,2),(2,3),(3,4),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),(13,14),(14,15),(15,16),(17,18),(18,19),(19,20),
]
FINGERTIPS = {4,8,12,16,20}
KNUCKLES   = {1,5,9,13,17}

def detect_hands(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands_det.process(rgb)
    if not res.multi_hand_landmarks:
        return {}
    h, w = frame.shape[:2]
    out = {}
    for lms, info in zip(res.multi_hand_landmarks, res.multi_handedness):
        label = info.classification[0].label
        pts = {}
        for idx, lm in enumerate(lms.landmark):
            pts[idx] = (int(np.clip(lm.x*w,0,w-1)),
                        int(np.clip(lm.y*h,0,h-1)))
        out[label] = pts
    return out

def lift_wrist(pts2d, depth):
    """Lift wrist landmark (idx 0) to normalised world 3D."""
    fh, fw = depth.shape
    px, py = pts2d[0]
    z =  float(depth[py, px])
    return np.array([
        (px - fw/2)/(fw/2),
        (fh/2 - py)/(fh/2),
        (1.0 - z)*2.0 - 1.0
    ], dtype=np.float64)

def lift_hand_full(pts2d, depth, prefix):
    """Lift all 21 landmarks for drawing finger skeleton."""
    fh, fw = depth.shape
    out = {}
    for idx, (px, py) in pts2d.items():
        z =  float(depth[py, px])
        out[f"{prefix}_{idx}"] = np.array([
            (px - fw/2)/(fw/2),
            (fh/2 - py)/(fh/2),
            (1.0 - z)*2.0 - 1.0
        ], dtype=np.float64)
    return out


# ══════════════════════════════════════════════════════════════════
# PANEL A — wrist trajectory scatter
# ══════════════════════════════════════════════════════════════════
def render_trail(l_trail, r_trail, panel_wh):
    pw, ph = panel_wh
    fig, ax = plt.subplots(figsize=(pw/100, ph/100), dpi=100)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    def _sc(trail, color):
        if len(trail) < 2: return
        pts = np.array(trail); n = len(pts)
        alp = np.linspace(0.12, 0.90, n)
        sz  = np.linspace(8, 22, n)
        for i in range(n):
            ax.scatter(pts[i,0], pts[i,1], c=color,
                       s=sz[i], alpha=alp[i], linewidths=0)

    _sc(l_trail, C_LEFT); _sc(r_trail, C_RIGHT)
    ax.set_xlim(0,1); ax.set_ylim(1,0)
    ax.set_xlabel("X", fontsize=7); ax.set_ylabel("Y", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.20, linestyle="--", linewidth=0.5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#cccccc")
    plt.tight_layout(pad=0.5)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    bw, bh = fig.canvas.get_width_height()
    img = cv2.cvtColor(buf.reshape(bh,bw,4)[:,:,1:4], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return cv2.resize(img, (pw, ph))


# ══════════════════════════════════════════════════════════════════
# PANEL B — FULL BODY 3D SKELETON
# ══════════════════════════════════════════════════════════════════
def render_full_skeleton(body: dict,
                         l_hand3d: dict,
                         r_hand3d: dict,
                         head_quat,
                         panel_wh):
    """
    body      : output of build_body()
    l_hand3d  : full 21-landmark left  hand dict (or {})
    r_hand3d  : full 21-landmark right hand dict (or {})
    head_quat : [x,y,z,w] or None
    """
    pw, ph = panel_wh
    fig = plt.figure(figsize=(pw/100, ph/100), dpi=100)
    fig.patch.set_facecolor("white")
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_facecolor("white")

    # ── BODY BONES ───────────────────────────────────────────────
    for (a, b, solid) in BODY_BONES:
        if a not in body or b not in body:
            continue
        pa, pb = body[a], body[b]
        ls = "-" if solid else "--"
        lw = 2.0 if solid else 1.2
        c  = "#888888" if solid else C_INFER
        ax.plot([pa[0],pb[0]], [pa[1],pb[1]], [pa[2],pb[2]],
                linestyle=ls, linewidth=lw, color=c, zorder=2)

    # ── BODY JOINTS ──────────────────────────────────────────────
    for name, pos in body.items():
        if name == "hip_mid":
            continue
        c = joint_colour(name)
        s = 80 if name == "head" else (55 if "wrist" in name else 35)
        ax.scatter(*pos, c=c, s=s, depthshade=False, zorder=5)

    # ── HEAD COORD AXES (RGB — matches Cortex top-right panel) ───
    head = body["head"]
    rot  = R.from_quat(head_quat).as_matrix() if head_quat else np.eye(3)
    L    = SHOULDER_W * 0.5
    for vec, col in [([L,0,0],"#27ae60"),   # X green
                     ([0,L,0],"#2980b9"),    # Y blue
                     ([0,0,L],"#e74c3c")]:   # Z red
        tip = head + rot @ np.array(vec)
        ax.plot([head[0],tip[0]], [head[1],tip[1]], [head[2],tip[2]],
                color=col, linewidth=2.5, zorder=6)

    # ── HAND FINGER SKELETON (optional — drawn on top of wrists) ─
    def _draw_hand(hand3d, bone_c, tip_c):
        pts = {int(k.split("_")[1]): hand3d[k]
               for k in hand3d}
        if not pts: return
        for (a_i, b_i) in HAND_BONES:
            if a_i in pts and b_i in pts:
                pa, pb = pts[a_i], pts[b_i]
                ax.plot([pa[0],pb[0]], [pa[1],pb[1]], [pa[2],pb[2]],
                        color="#cccccc", linewidth=1.0, zorder=3)
        for idx, pos in pts.items():
            if idx in FINGERTIPS:  c, s = tip_c, 30
            elif idx in KNUCKLES:  c, s = bone_c, 20
            else:                  c, s = C_GREY, 10
            ax.scatter(*pos, c=c, s=s, depthshade=False, zorder=4)

    _draw_hand(l_hand3d, C_LEFT,  "#27ae60")
    _draw_hand(r_hand3d, C_RIGHT, "#c0392b")

    # ── AUTO-SCALE AXES ──────────────────────────────────────────
    all_pts = np.array(list(body.values()))
    if l_hand3d: all_pts = np.vstack([all_pts, list(l_hand3d.values())])
    if r_hand3d: all_pts = np.vstack([all_pts, list(r_hand3d.values())])
    for axis in range(3):
        mn, mx = all_pts[:,axis].min(), all_pts[:,axis].max()
        pad = max((mx-mn)*0.25, 0.15)
        [ax.set_xlim, ax.set_ylim, ax.set_zlim][axis](mn-pad, mx+pad)

    # ── VIEW + STYLE ─────────────────────────────────────────────
    ax.view_init(elev=10, azim=-65)        # matches Cortex bottom-right
    ax.set_xlabel("X", fontsize=6, labelpad=1)
    ax.set_ylabel("Y", fontsize=6, labelpad=1)
    ax.set_zlabel("Z", fontsize=6, labelpad=1)
    ax.tick_params(labelsize=5)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#e0e0e0")
    ax.yaxis.pane.set_edgecolor("#e0e0e0")
    ax.zaxis.pane.set_edgecolor("#e0e0e0")
    ax.grid(True, alpha=0.20, linewidth=0.4)
    plt.tight_layout(pad=0.2)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    bw, bh = fig.canvas.get_width_height()
    img = cv2.cvtColor(buf.reshape(bh,bw,4)[:,:,1:4], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return cv2.resize(img, (pw, ph))


# ══════════════════════════════════════════════════════════════════
# COMPOSE
# ══════════════════════════════════════════════════════════════════
def compose(vid, trail, skel):
    canvas = np.ones((OUT_H, OUT_W, 3), dtype=np.uint8) * 255
    canvas[:, :VID_W] = cv2.resize(vid, (VID_W, OUT_H))
    ph = OUT_H // 2
    canvas[:ph, VID_W:] = trail
    canvas[ph:, VID_W:] = skel
    cv2.line(canvas, (VID_W, 0),  (VID_W, OUT_H), (200,200,200), 1)
    cv2.line(canvas, (VID_W, ph), (OUT_W, ph),     (200,200,200), 1)
    return canvas


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {INPUT_VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Load IMU if available
    imu_quats = load_imu(MOTION_JSON, VTS_JSON, fps)

    out = cv2.VideoWriter(OUTPUT_VIDEO,
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps, (OUT_W, OUT_H))

    wrist_filt_l = JointFilter()
    wrist_filt_r = JointFilter()
    hand_filt_l  = JointFilter()
    hand_filt_r  = JointFilter()

    l_trail = deque(maxlen=TRAIL_LEN)
    r_trail = deque(maxlen=TRAIL_LEN)

    HEAD_POS = np.array([0.0, 0.0, 0.0])   # camera = world origin

    PANEL_H   = OUT_H // 2
    blank_top = np.ones((PANEL_H,         PANEL_W, 3), dtype=np.uint8) * 248
    blank_bot = np.ones((OUT_H - PANEL_H, PANEL_W, 3), dtype=np.uint8) * 248
    last_trail = blank_top.copy()
    last_skel  = blank_bot.copy()

    # Default wrist positions: arms hanging at sides
    l_wrist_w = HEAD_POS + np.array([-SHOULDER_W/2, -(NECK_DROP + 0.5), 0.1])
    r_wrist_w = HEAD_POS + np.array([+SHOULDER_W/2, -(NECK_DROP + 0.5), 0.1])
    last_l_hand3d: dict = {}
    last_r_hand3d: dict = {}

    frame_no = 0
    t_sec    = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1
        t_sec += 1.0 / fps

        # ── IMU orientation ──────────────────────────────────────
        head_quat = None
        if imu_quats and frame_no - 1 < len(imu_quats):
            head_quat = imu_quats[frame_no - 1]

        # ── Depth + hands ─────────────────────────────────────────
        work    = cv2.resize(frame, (WORK_W, WORK_H))
        depth   = get_depth(work)
        hands2d = detect_hands(work)

        detected_l = "Left"  in hands2d
        detected_r = "Right" in hands2d

        # ── Wrist positions in world space ───────────────────────
        if detected_l:
            raw_w = {"w": lift_wrist(hands2d["Left"], depth)}
            smo_w = wrist_filt_l.smooth(raw_w, t_sec)
            l_wrist_w = smo_w["w"]

            raw_h = lift_hand_full(hands2d["Left"], depth, "l")
            last_l_hand3d = hand_filt_l.smooth(raw_h, t_sec)

            px, py = hands2d["Left"][0]
            l_trail.append(np.array([px/WORK_W, py/WORK_H]))

        if detected_r:
            raw_w = {"w": lift_wrist(hands2d["Right"], depth)}
            smo_w = wrist_filt_r.smooth(raw_w, t_sec)
            r_wrist_w = smo_w["w"]

            raw_h = lift_hand_full(hands2d["Right"], depth, "r")
            last_r_hand3d = hand_filt_r.smooth(raw_h, t_sec)

            px, py = hands2d["Right"][0]
            r_trail.append(np.array([px/WORK_W, py/WORK_H]))

        # ── Build full body skeleton ──────────────────────────────
        body = build_body(HEAD_POS, head_quat, l_wrist_w, r_wrist_w)

        # ── Render panels ─────────────────────────────────────────
        trail_img = render_trail(l_trail, r_trail, (PANEL_W, PANEL_H))
        skel_img  = render_full_skeleton(
            body,
            last_l_hand3d,
            last_r_hand3d,
            head_quat,
            (PANEL_W, OUT_H - PANEL_H)
        )
        last_trail = trail_img
        last_skel  = skel_img

        canvas = compose(frame, trail_img, skel_img)
        out.write(canvas)

        if frame_no % 30 == 0:
            hands_str = list(hands2d.keys()) or ["none"]
            print(f"  frame {frame_no:4d} | hands={hands_str}")

    cap.release()
    out.release()
    hands_det.close()
    print(f"\n✅  Done  →  {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()