"""
cortex_final.py
===============
Definitive Cortex-style 3D hand visualization.

All 6 gaps from previous versions fixed:
  1. Shared world origin — both hands anchored to frame centre, not per-wrist
  2. Z noise suppressed — stronger One-Euro filter on depth axis only
  3. Correct view angle — elev=20 azim=-60 matches Cortex exactly
  4. Trail in pixel XY space — stable 2D workspace map (not noisy MiDaS Z)
  5. Auto-scaled axes — skeleton fills the panel every frame
  6. Tight panel layout — matches Cortex left-video / top-right-trail / bot-right-skeleton

Output: cortex_final_output.mp4
"""

import cv2
import math
import torch
import numpy as np
import mediapipe as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from collections import deque

# ══════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════
INPUT_VIDEO  = "input/devin_gp_video2.mp4"
OUTPUT_VIDEO = "output/cortex_final_output.mp4"

TRAIL_LEN   = 150        # wrist trajectory history (frames)
WORK_W      = 640        # working resolution (keeps MiDaS fast)
WORK_H      = 480

# Output canvas  (Cortex proportions)
OUT_W, OUT_H = 1280, 720
VID_W        = 854        # left panel
PANEL_W      = OUT_W - VID_W   # right panels = 426px

# One-Euro filter — separate tuning for XY (tight) vs Z (heavier smooth)
MIN_CUTOFF_XY = 1.5
BETA_XY       = 0.05
MIN_CUTOFF_Z  = 0.8     # heavier low-pass on depth (MiDaS is noisy)
BETA_Z        = 0.02

# Colours — match Cortex exactly (green=left, red=right)
C_LEFT  = "#2ecc71"
C_RIGHT = "#e74c3c"
C_GREY  = "#7f8c8d"
C_BONE  = "#bdc3c7"

# ══════════════════════════════════════════════════════════════════
# ONE-EURO FILTER  (adaptive low-pass for tracking)
# ══════════════════════════════════════════════════════════════════
class _OEF:
    def __init__(self, mc, beta, dc=1.0):
        self.mc, self.beta, self.dc = mc, beta, dc
        self.xp = self.dxp = self.tp = None
        self.dxp = 0.0

    @staticmethod
    def _a(c, dt): return 1.0 / (1.0 + 1.0 / (2 * math.pi * c * max(dt, 1e-6)))

    def __call__(self, x, t):
        if self.tp is None:
            self.xp = x; self.tp = t; return x
        dt = max(t - self.tp, 1e-6)
        dx = (x - self.xp) / dt
        dxf = self._a(self.dc, dt) * dx + (1 - self._a(self.dc, dt)) * self.dxp
        xf  = self._a(self.mc + self.beta * abs(dxf), dt) * x + \
              (1 - self._a(self.mc + self.beta * abs(dxf), dt)) * self.xp
        self.xp = xf; self.dxp = dxf; self.tp = t
        return xf


class JointFilter:
    """Per-joint, per-axis One-Euro filter with tighter Z smoothing."""
    def __init__(self):
        self._f = {}

    def smooth(self, pts3d: dict, t: float) -> dict:
        out = {}
        for name, vec in pts3d.items():
            row = []
            for ax in range(3):
                key = (name, ax)
                if key not in self._f:
                    if ax == 2:   # Z axis — heavier smoothing
                        self._f[key] = _OEF(MIN_CUTOFF_Z, BETA_Z)
                    else:
                        self._f[key] = _OEF(MIN_CUTOFF_XY, BETA_XY)
                row.append(self._f[key](vec[ax], t))
            out[name] = np.array(row, dtype=np.float64)
        return out


# ══════════════════════════════════════════════════════════════════
# MIDAS DEPTH
# ══════════════════════════════════════════════════════════════════
print("Loading MiDaS …")
midas     = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()
device    = torch.device("cpu")
midas.to(device)
midas_tf  = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

def get_depth(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inp = midas_tf(rgb).to(device)
    with torch.no_grad():
        p = midas(inp)
        p = torch.nn.functional.interpolate(
            p.unsqueeze(1), size=rgb.shape[:2],
            mode="bicubic", align_corners=False).squeeze()
    d = p.cpu().numpy().astype(np.float32)
    mn, mx = d.min(), d.max()
    return (d - mn) / (mx - mn + 1e-8)


# ══════════════════════════════════════════════════════════════════
# MEDIAPIPE HANDS
# ══════════════════════════════════════════════════════════════════
print("Loading MediaPipe Hands …")
mp_hands = mp.solutions.hands
hands_det = mp_hands.Hands(
    static_image_mode=False, max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Full 21-landmark hand skeleton
HAND_BONES = [
    (0,1),(0,5),(0,9),(0,13),(0,17),(5,9),(9,13),(13,17),
    (1,2),(2,3),(3,4),
    (5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
]
FINGERTIPS = {4, 8, 12, 16, 20}
KNUCKLES   = {1, 5, 9, 13, 17}


def detect_hands(frame: np.ndarray) -> dict:
    """Returns {'Left': {idx:(px,py)}, 'Right': {idx:(px,py)}}"""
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
            px = int(np.clip(lm.x * w, 0, w - 1))
            py = int(np.clip(lm.y * h, 0, h - 1))
            pts[idx] = (px, py)
        out[label] = pts
    return out


# ══════════════════════════════════════════════════════════════════
# 2D → 3D LIFT
# FIX 1: single shared world frame (frame centre = origin)
# FIX 2: stronger smoothing on Z applied in JointFilter above
# ══════════════════════════════════════════════════════════════════
def lift_to_world(pts2d: dict, depth: np.ndarray, label_prefix: str) -> dict:
    """
    Convert pixel landmarks to 3D world coords.
    ALL hands share the SAME coordinate frame (frame centre = 0,0,0).
    Prefix the landmark keys with label so Left/Right don't collide.
    """
    fh, fw = depth.shape
    out = {}
    for idx, (px, py) in pts2d.items():
        z  = float(depth[py, px])
        X  =  (px - fw / 2) / (fw / 2)
        Y  =  (fh / 2 - py) / (fh / 2)
        Z  =  (1.0 - z) * 2.0 - 1.0      # near=+1, far=-1
        out[f"{label_prefix}_{idx}"] = np.array([X, Y, Z], dtype=np.float64)
    return out


# ══════════════════════════════════════════════════════════════════
# PANEL A — wrist trajectory in PIXEL XY space
# FIX 4: use raw pixel coords not MiDaS Z → stable, matches Cortex
# ══════════════════════════════════════════════════════════════════
def render_trail(l_trail: deque, r_trail: deque, panel_wh: tuple) -> np.ndarray:
    pw, ph = panel_wh
    fig, ax = plt.subplots(figsize=(pw/100, ph/100), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    def _scatter(trail, color):
        if len(trail) < 2:
            return
        pts = np.array(trail)     # (N, 2)  pixel x,y normalised 0→1
        n   = len(pts)
        alphas = np.linspace(0.12, 0.90, n)
        sizes  = np.linspace(8,   22,   n)
        for i in range(n):
            ax.scatter(pts[i, 0], pts[i, 1], c=color,
                       s=sizes[i], alpha=alphas[i], linewidths=0)

    _scatter(l_trail, C_LEFT)
    _scatter(r_trail, C_RIGHT)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(1.0, 0.0)          # Y flipped: 0=top matches image coords
    ax.set_xlabel("X (screen)", fontsize=7, labelpad=2)
    ax.set_ylabel("Y (screen)", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.20, linestyle="--", linewidth=0.5)
    # clean Cortex look — no title text, minimal chrome
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color("#cccccc")
    plt.tight_layout(pad=0.5)

    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    bw, bh = fig.canvas.get_width_height()
    buf = buf.reshape((bh, bw, 4))
    img = cv2.cvtColor(buf[:, :, 1:4], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return cv2.resize(img, (pw, ph))


# ══════════════════════════════════════════════════════════════════
# PANEL B — 3D skeleton
# FIX 3: correct view angle (elev=20, azim=-60)
# FIX 5: auto-scaled axes per frame
# ══════════════════════════════════════════════════════════════════
def render_skeleton(world3d: dict, panel_wh: tuple) -> np.ndarray:
    """
    world3d: {'Left_0': array, 'Left_1': ..., 'Right_0': ..., ...}
    All coords in same shared frame.
    """
    pw, ph = panel_wh
    fig = plt.figure(figsize=(pw/100, ph/100), dpi=100)
    fig.patch.set_facecolor("white")
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_facecolor("white")

    def _draw_hand(label, bone_c, tip_c):
        pts = {int(k.split("_")[1]): world3d[k]
               for k in world3d if k.startswith(label + "_")}
        if not pts:
            return
        for (a, b) in HAND_BONES:
            if a in pts and b in pts:
                pa, pb = pts[a], pts[b]
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]],
                        color=C_BONE, linewidth=1.6, zorder=2)
        for idx, pos in pts.items():
            if idx in FINGERTIPS:
                c, s = tip_c, 55
            elif idx in KNUCKLES:
                c, s = bone_c, 35
            elif idx == 0:
                c, s = bone_c, 50
            else:
                c, s = C_GREY, 16
            ax.scatter(*pos, c=c, s=s, depthshade=False, zorder=5)

    _draw_hand("Left",  C_LEFT,  "#27ae60")
    _draw_hand("Right", C_RIGHT, "#c0392b")

    # ── FIX 5: auto-scale axes to the actual joint spread ────────────
    if world3d:
        all_pts = np.array(list(world3d.values()))
        margin  = 0.12
        for axis, (mn, mx) in enumerate(
                zip(all_pts.min(axis=0), all_pts.max(axis=0))):
            pad = max((mx - mn) * 0.3, margin)
            mn -= pad; mx += pad
            if axis == 0: ax.set_xlim(mn, mx)
            if axis == 1: ax.set_ylim(mn, mx)
            if axis == 2: ax.set_zlim(mn, mx)
    else:
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.6, 0.6)
        ax.set_zlim(-0.6, 0.6)

    # ── FIX 3: view angle matching Cortex bottom-right panel ─────────
    ax.view_init(elev=20, azim=-60)

    # Light coordinate axis arrows (small, Cortex style)
    orig = np.zeros(3)
    L = 0.10
    for vec, col in [([L,0,0],"#27ae60"), ([0,L,0],"#2980b9"), ([0,0,L],"#e74c3c")]:
        ax.quiver(*orig, *vec, color=col, linewidth=1.2,
                  arrow_length_ratio=0.4, normalize=False)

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
    ax.grid(True, alpha=0.25, linewidth=0.4)

    plt.tight_layout(pad=0.2)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    bw, bh = fig.canvas.get_width_height()
    buf = buf.reshape((bh, bw, 4))
    img = cv2.cvtColor(buf[:, :, 1:4], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return cv2.resize(img, (pw, ph))


# ══════════════════════════════════════════════════════════════════
# COMPOSE — Cortex layout
# ══════════════════════════════════════════════════════════════════
def compose(vid: np.ndarray, trail: np.ndarray, skel: np.ndarray) -> np.ndarray:
    canvas = np.ones((OUT_H, OUT_W, 3), dtype=np.uint8) * 255
    canvas[:, :VID_W] = cv2.resize(vid, (VID_W, OUT_H))
    ph = OUT_H // 2
    canvas[:ph, VID_W:] = trail
    canvas[ph:, VID_W:] = skel
    # thin separators
    cv2.line(canvas, (VID_W, 0),  (VID_W, OUT_H), (200, 200, 200), 1)
    cv2.line(canvas, (VID_W, ph), (OUT_W, ph),     (200, 200, 200), 1)
    return canvas


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
def main():
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {INPUT_VIDEO}")

    fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out  = cv2.VideoWriter(OUTPUT_VIDEO,
                           cv2.VideoWriter_fourcc(*'mp4v'),
                           fps, (OUT_W, OUT_H))

    filt_l = JointFilter()
    filt_r = JointFilter()

    # FIX 4: trail stores PIXEL XY (normalised 0→1) not 3D coords
    l_trail = deque(maxlen=TRAIL_LEN)
    r_trail = deque(maxlen=TRAIL_LEN)

    PANEL_H   = OUT_H // 2
    blank_top = np.ones((PANEL_H,          PANEL_W, 3), dtype=np.uint8) * 248
    blank_bot = np.ones((OUT_H - PANEL_H,  PANEL_W, 3), dtype=np.uint8) * 248
    last_trail = blank_top.copy()
    last_skel  = blank_bot.copy()
    last_world: dict = {}

    frame_no = 0
    t_sec    = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1
        t_sec += 1.0 / fps

        work    = cv2.resize(frame, (WORK_W, WORK_H))
        depth   = get_depth(work)
        hands2d = detect_hands(work)

        world3d: dict = {}

        for label, pts2d in hands2d.items():
            prefix = label   # "Left" or "Right"

            # lift to shared world frame
            raw = lift_to_world(pts2d, depth, prefix)

            # smooth — separate filter banks per hand
            if label == "Left":
                smoothed = filt_l.smooth(raw, t_sec)
            else:
                smoothed = filt_r.smooth(raw, t_sec)

            world3d.update(smoothed)

            # FIX 4: trail = normalised pixel XY of wrist (lm 0), not 3D Z
            wx, wy = pts2d[0]
            trail_pt = np.array([wx / WORK_W, wy / WORK_H])
            if label == "Left":
                l_trail.append(trail_pt)
            else:
                r_trail.append(trail_pt)

        detected = bool(world3d)

        if detected:
            last_world.update(world3d)   # ghost: keep last known positions

        # always render panels (hold last good frame on miss)
        if detected:
            trail_img = render_trail(l_trail, r_trail,
                                     (PANEL_W, PANEL_H))
            skel_img  = render_skeleton(last_world,
                                        (PANEL_W, OUT_H - PANEL_H))
            last_trail = trail_img
            last_skel  = skel_img
        else:
            trail_img = last_trail
            skel_img  = last_skel

        canvas = compose(frame, trail_img, skel_img)
        out.write(canvas)

        if frame_no % 30 == 0:
            hands_str = list(hands2d.keys()) if hands2d else ["none"]
            print(f"  frame {frame_no:4d} | detected: {hands_str}")

    cap.release()
    out.release()
    hands_det.close()
    print(f"\n✅  Done  →  {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()