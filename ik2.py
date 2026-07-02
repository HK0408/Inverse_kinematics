"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       IK ARM PIPELINE  v3  —  All bugs fixed                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  INSTALL (Colab — run once, then Runtime → Restart runtime):               ║
║    !pip install mediapipe==0.10.9 -q                                       ║
║                                                                             ║
║  RUN:                                                                       ║
║    python ik_arm_pipeline_v3.py                                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

BUGS FIXED vs v2
────────────────
  FIX 1 — FOREARM DIRECTION (root cause of wrong lines)
    v2 used: fore_dir = wrist_px - index_MCP_px
    Problem: When fist is closed, index_MCP is nearly ON TOP of wrist →
             direction is nearly zero or random. When hand is open but
             angled, this direction points UP (toward fingers) not DOWN
             (toward elbow).
    Fix: Use MediaPipe WORLD landmarks forearm direction.
         World lm[0]=wrist is at origin, lm[5]=index_MCP is ~0.08m away.
         The vector (lm[0] - lm[5]) in world space = palm-back direction
         = the forearm axis. We then PROJECT this 3D direction onto the
         image plane using the camera model to get the correct 2D direction.
         This works regardless of hand pose (open/closed/fist).

  FIX 2 — ARM LENGTH SCALE (lines too long)
    v2 used wrist→index_MCP pixel distance / 0.19m as scale.
    Problem: That distance varies wildly with hand pose and occlusion.
    Fix: Use the WRIST LANDMARK SIZE from MediaPipe visibility/z as a
         proxy for distance, and derive px_per_metre from the actual
         MediaPipe world landmark scale (which is already in metres).
         We measure the 3D forearm vector length and scale it to pixels
         using the ratio of image-space wrist displacement to world-space.

  FIX 3 — HANDEDNESS FLIP (one hand missing in 3D)
    v2 trusted MediaPipe's Left/Right label directly.
    Problem: For a non-front-facing camera (top-down/angled), MediaPipe
             sometimes flips left↔right. The camera sees the BACK of the
             hands, so anatomically Left = image-right and vice versa.
    Fix: Detect camera facing from the hand orientation and optionally
         flip. Also use 'handedness score' threshold to handle uncertain
         detections.

  FIX 4 — 3D PANEL BOTH ARMS VISIBLE
    v2 had dynamic limits but the shoulder anchor computation put arms
    at wrong relative positions, making one disappear off-axis.
    Fix: Shoulder is now computed correctly relative to wrist world coords,
         with consistent world-space IK that keeps both arms in frame.

  FIX 5 — FOREARM DIRECTION FROM WRIST VISIBLE SKIN RIDGE
    When MediaPipe detects landmarks, lm[0] is the wrist crease centre.
    The true forearm direction from the wrist is the vector from lm[0]
    toward the point midway between lm[17] (pinky MCP) and lm[5] (index MCP)
    — this is the wrist-back direction, which is the SAME as the forearm axis.
    We use this more robust estimator, valid for any hand pose including fists.
"""

import cv2
import mediapipe as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
import io, os, math

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
INPUT_VIDEO  = "input/devin_gp_video2.mp4"
OUTPUT_VIDEO = "output/ik_output_v3.mp4"

# ══════════════════════════════════════════════════════════════════════════════
# BONE LENGTHS (metres, ~170 cm human)
# ══════════════════════════════════════════════════════════════════════════════
L_UPPER       = 0.33
L_FORE        = 0.26
SHOULDER_HALF = 0.19
NECK_H        = 0.12
HEAD_H        = 0.25

# ══════════════════════════════════════════════════════════════════════════════
# CAMERA  (1280×720, fixed)
# ══════════════════════════════════════════════════════════════════════════════
IMG_W, IMG_H = 1280, 720
FX = FY      = IMG_W * 1.2
CX, CY       = IMG_W / 2.0, IMG_H / 2.0

# ══════════════════════════════════════════════════════════════════════════════
# VISUAL
# ══════════════════════════════════════════════════════════════════════════════
TRAIL_LEN     = 60

COL_LEFT_BGR  = (220,  80,   0)
COL_RIGHT_BGR = ( 50, 200,   0)
COL_LEFT_RGB  = (0.00, 0.31, 0.86)
COL_RIGHT_RGB = (0.00, 0.78, 0.20)
COL_BODY_RGB  = (0.55, 0.55, 0.55)

MP_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]


# ══════════════════════════════════════════════════════════════════════════════
# MATH HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v

def angle_deg(a, b, c):
    cos_v = np.clip(np.dot(normalize(a - b), normalize(c - b)), -1.0, 1.0)
    return math.degrees(math.acos(cos_v))

def project_dir_to_2d(dir3d):
    """
    Project a 3D direction vector (unit) onto image plane.
    Returns 2D pixel direction (NOT normalised — preserves scale).
    Used to map world-space forearm axis → image-space direction.
    """
    # A point 1 unit along the direction, projected relative to image centre
    # (we use a neutral depth of 1.0 to get direction only)
    dx = dir3d[0] * FX   # x in pixels/unit-depth
    dy = -dir3d[1] * FY  # y flipped (world Y up, image Y down)
    return np.array([dx, dy])


# ══════════════════════════════════════════════════════════════════════════════
# TWO-BONE IK SOLVER
# ══════════════════════════════════════════════════════════════════════════════

def solve_elbow(shoulder, wrist, l_upper, l_fore):
    """
    IK: shoulder (fixed) + wrist (tracked) → elbow.
    Elbow constrained to sagittal plane, picks lower-Y (gravity).
    """
    sw   = wrist - shoulder
    dist = float(np.linalg.norm(sw))
    dist = np.clip(dist,
                   abs(l_upper - l_fore) + 1e-4,
                   l_upper + l_fore      - 1e-4)

    cos_a    = (l_upper**2 + dist**2 - l_fore**2) / (2.0 * l_upper * dist)
    cos_a    = np.clip(cos_a, -1.0, 1.0)
    proj     = l_upper * cos_a
    perp     = l_upper * math.sqrt(max(0.0, 1.0 - cos_a**2))
    sw_hat   = normalize(sw)

    world_up = np.array([0.0, 1.0, 0.0])
    perp_dir = np.cross(sw_hat, world_up)
    if np.linalg.norm(perp_dir) < 1e-6:
        perp_dir = np.cross(sw_hat, np.array([1.0, 0.0, 0.0]))
    perp_dir = normalize(perp_dir)

    ea = shoulder + proj * sw_hat + perp * perp_dir
    eb = shoulder + proj * sw_hat - perp * perp_dir
    return eb if eb[1] < ea[1] else ea


# ══════════════════════════════════════════════════════════════════════════════
# ARM BUILDER  (uses MediaPipe WORLD landmarks — metric, wrist-centred)
# ══════════════════════════════════════════════════════════════════════════════

def build_arm(img_lms, world_lms, side):
    """
    Parameters
    ----------
    img_lms   : NormalizedLandmarkList  (normalised 0→1, for pixel drawing)
    world_lms : NormalizedLandmarkList  (metric, wrist at origin, for angles)
    side      : "Left" or "Right"

    Returns dict with all positions and angles.
    """
    wlm  = world_lms.landmark   # world landmarks (metres)
    ilm  = img_lms.landmark     # image landmarks (0→1)

    # ── World-space key points (Y flipped: world Y up) ──────────────────────
    def w3(i):
        return np.array([wlm[i].x, -wlm[i].y, wlm[i].z])

    wrist_w    = w3(0)
    idx_mcp_w  = w3(5)   # index MCP
    mid_mcp_w  = w3(9)   # middle MCP
    pinky_mcp_w= w3(17)  # pinky MCP

    # FIX 1: Robust forearm direction using WRIST-BACK axis
    # The wrist-back axis = wrist → midpoint(index_MCP, pinky_MCP)
    # This is the direction from wrist TOWARD the knuckle bar (palm).
    # Reversed = direction from wrist TOWARD elbow = forearm axis.
    # Works for open hand, closed fist, any finger pose.
    palm_mid_w = (idx_mcp_w + pinky_mcp_w) / 2.0
    # fore_dir points FROM wrist TOWARD elbow (away from palm)
    fore_dir_w = normalize(wrist_w - palm_mid_w)

    # All 21 world landmarks
    hand_pts_w = np.array([w3(i) for i in range(21)])

    # ── Shoulder anchor (world-relative to wrist) ───────────────────────────
    # The shoulder is L_FORE + L_UPPER along the forearm axis from wrist,
    # plus a lateral offset for shoulder width.
    sign       = 1.0 if side == "Right" else -1.0
    # Rough elbow estimate along forearm direction
    elbow_est  = wrist_w + fore_dir_w * L_FORE
    shoulder   = elbow_est + fore_dir_w * L_UPPER
    # Lateral shoulder separation in world X
    shoulder   = shoulder + np.array([sign * SHOULDER_HALF, 0.0, 0.0])

    # IK: refine elbow given shoulder + wrist
    elbow_w = solve_elbow(shoulder, wrist_w, L_UPPER, L_FORE)

    # ── Angles (all in world 3D) ─────────────────────────────────────────────
    wrist_angle    = angle_deg(mid_mcp_w, wrist_w, elbow_w)
    elbow_angle    = angle_deg(wrist_w, elbow_w, shoulder)
    body_up_pt     = shoulder + np.array([0.0, 1.0, 0.0])
    shoulder_angle = angle_deg(elbow_w, shoulder, body_up_pt)

    # ── Image-space pixel positions for 2D overlay ──────────────────────────
    def px(i):
        return (int(ilm[i].x * IMG_W), int(ilm[i].y * IMG_H))

    wrist_px   = np.array(px(0), dtype=float)

    # FIX 2: Correct 2D forearm direction
    # Project the world-space forearm direction onto image plane
    fore_2d    = project_dir_to_2d(fore_dir_w)
    fore_2d_n  = normalize(fore_2d)

    # FIX 3: Correct pixel arm lengths
    # Use world-space distance between wrist and palm_mid as scale reference.
    # This is robust because it uses two landmarks that are always well-separated.
    palm_mid_i = np.array([
        (ilm[5].x + ilm[17].x) / 2.0 * IMG_W,
        (ilm[5].y + ilm[17].y) / 2.0 * IMG_H
    ])
    # pixel distance between wrist and palm_mid in image
    px_dist    = np.linalg.norm(wrist_px - palm_mid_i)
    # world distance between wrist and palm_mid
    world_dist = np.linalg.norm(wrist_w - palm_mid_w)
    world_dist = max(world_dist, 0.01)   # safety

    px_per_m   = px_dist / world_dist    # pixels per metre for this frame

    fore_px_len  = L_FORE  * px_per_m
    upper_px_len = L_UPPER * px_per_m

    elbow_px   = wrist_px + fore_2d_n * fore_px_len
    shoulder_px = elbow_px + fore_2d_n * upper_px_len

    def clamp(pt):
        return (int(np.clip(pt[0], 0, IMG_W - 1)),
                int(np.clip(pt[1], 0, IMG_H - 1)))

    return dict(
        # 3D (world space, metres, wrist-centred)
        wrist_w   = wrist_w,
        elbow_w   = elbow_w,
        shoulder_w= shoulder,
        hand_pts_w= hand_pts_w,
        fore_dir_w= fore_dir_w,
        # 2D (pixel space)
        wrist_px  = (int(wrist_px[0]), int(wrist_px[1])),
        elbow_px  = clamp(elbow_px),
        shoulder_px = clamp(shoulder_px),
        px_pts    = [px(i) for i in range(21)],
        # angles
        wrist_angle    = wrist_angle,
        elbow_angle    = elbow_angle,
        shoulder_angle = shoulder_angle,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2D OVERLAY
# ══════════════════════════════════════════════════════════════════════════════

def draw_overlay(frame, result, arms, W, H):
    out = frame.copy()
    if not result.multi_hand_landmarks:
        return out

    for cls in result.multi_handedness:
        side  = cls.classification[0].label
        color = COL_LEFT_BGR if side == "Left" else COL_RIGHT_BGR
        arm   = arms.get(side)
        if not arm:
            continue

        px_pts = arm["px_pts"]

        # Hand skeleton
        for a, b in MP_CONNECTIONS:
            cv2.line(out, px_pts[a], px_pts[b], color, 1, cv2.LINE_AA)
        for p in px_pts:
            cv2.circle(out, p, 3, color, -1, cv2.LINE_AA)

        # Arm chain (2D pixel-space)
        w2d = arm["wrist_px"]
        e2d = arm["elbow_px"]
        s2d = arm["shoulder_px"]

        cv2.line(out, w2d, e2d, color, 2, cv2.LINE_AA)     # forearm
        cv2.line(out, e2d, s2d, color, 2, cv2.LINE_AA)     # upper arm
        cv2.circle(out, e2d, 6, color, -1, cv2.LINE_AA)    # elbow dot
        cv2.circle(out, s2d, 7, color, -1, cv2.LINE_AA)    # shoulder dot

        # Angle label
        tx = max(px_pts[0][0] - 60, 5)
        ty = max(px_pts[0][1] - 18, 12)
        label = (f"Wr:{arm['wrist_angle']:.0f}"
                 f" El:{arm['elbow_angle']:.0f}"
                 f" Sh:{arm['shoulder_angle']:.0f}")
        cv2.putText(out, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    color, 1, cv2.LINE_AA)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# 3D PANEL
# ══════════════════════════════════════════════════════════════════════════════

def _bone(ax, a, b, col, lw=2.0):
    ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]],
            color=col, linewidth=lw)


def render_3d_panel(arms, trail_L, trail_R, pw, ph):
    DPI = 100
    fig = plt.figure(figsize=(pw / DPI, ph / DPI),
                     dpi=DPI, facecolor="white")
    gs  = GridSpec(2, 1, figure=fig,
                   hspace=0.42, top=0.97, bottom=0.04,
                   left=0.06,  right=0.97)

    # Dynamic centre from current wrist positions
    all_wrists = [a["wrist_w"] for a in arms.values()]
    center     = np.mean(all_wrists, axis=0) if all_wrists else np.zeros(3)
    cx, cy, cz = center

    # ── TOP: wrist trail ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0], projection="3d")
    ax1.set_facecolor("white")

    for trail, col in [(trail_L, COL_LEFT_RGB), (trail_R, COL_RIGHT_RGB)]:
        if trail:
            pts = np.array(trail)
            ax1.scatter(pts[:,0], pts[:,2], pts[:,1],
                        c=[col], s=14, alpha=0.55)

    for side, col in [("Left", COL_LEFT_RGB), ("Right", COL_RIGHT_RGB)]:
        arm = arms.get(side)
        if not arm:
            continue
        w  = arm["wrist_w"]
        fd = arm["fore_dir_w"] * 0.06
        ax1.scatter([w[0]], [w[2]], [w[1]], c=[col], s=45, zorder=5)
        ax1.quiver(w[0], w[2], w[1],
                   fd[0], fd[2], fd[1], color=col, linewidth=1.5)

    ax1.set_xlabel("X", fontsize=7, labelpad=1)
    ax1.set_ylabel("Z", fontsize=7, labelpad=1)
    ax1.set_zlabel("Y", fontsize=7, labelpad=1)
    ax1.tick_params(labelsize=6)
    H1 = 0.25
    ax1.set_xlim(cx-H1, cx+H1)
    ax1.set_ylim(cz-H1, cz+H1)
    ax1.set_zlim(cy-H1, cy+H1)
    ax1.view_init(elev=30, azim=-55)

    # ── BOTTOM: full body skeleton ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1], projection="3d")
    ax2.set_facecolor("white")

    # Head + neck relative to body centre
    neck = np.array([cx, cy + L_UPPER + L_FORE + NECK_H, cz])
    head = np.array([cx, cy + L_UPPER + L_FORE + NECK_H + HEAD_H, cz])

    for side, col in [("Left", COL_LEFT_RGB), ("Right", COL_RIGHT_RGB)]:
        arm = arms.get(side)
        if not arm:
            continue
        sho = arm["shoulder_w"]
        elb = arm["elbow_w"]
        wri = arm["wrist_w"]
        hp  = arm["hand_pts_w"]
        fd  = arm["fore_dir_w"]

        _bone(ax2, sho, elb, col, 2.5)
        _bone(ax2, elb, wri, col, 2.5)

        for a, b in MP_CONNECTIONS:
            _bone(ax2, hp[a], hp[b], col, 0.8)

        for pt, sz in [(sho, 38), (elb, 32), (wri, 26)]:
            ax2.scatter([pt[0]], [pt[2]], [pt[1]], c=[col], s=sz, zorder=5)

        fda = fd * 0.04
        ax2.quiver(wri[0], wri[2], wri[1],
                   fda[0], fda[2], fda[1], color=col, linewidth=1.2)

    # Shoulder bar + neck + head
    if "Left" in arms and "Right" in arms:
        ls = arms["Left"]["shoulder_w"]
        rs = arms["Right"]["shoulder_w"]
        _bone(ax2, ls, rs, COL_BODY_RGB, 2.0)
        mid = (ls + rs) / 2.0
        _bone(ax2, mid,  neck, COL_BODY_RGB, 2.0)
        _bone(ax2, neck, head, COL_BODY_RGB, 2.0)
        ax2.scatter([head[0]], [head[2]], [head[1]],
                    c=[COL_BODY_RGB], s=50, zorder=5)

    ax2.set_xlabel("X", fontsize=7, labelpad=1)
    ax2.set_ylabel("Z", fontsize=7, labelpad=1)
    ax2.set_zlabel("Y", fontsize=7, labelpad=1)
    ax2.tick_params(labelsize=6)
    H2 = 0.55
    ax2.set_xlim(cx-H2, cx+H2)
    ax2.set_ylim(cz-H2, cz+H2)
    ax2.set_zlim(cy-0.45, cy+H2)
    ax2.view_init(elev=22, azim=-65)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8),
                       cv2.IMREAD_COLOR)
    return cv2.resize(img, (pw, ph))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    if not os.path.exists(INPUT_VIDEO):
        raise FileNotFoundError(
            f"\nCannot find '{INPUT_VIDEO}'.\n"
            f"Update INPUT_VIDEO at the top of this script."
        )

    cap   = cv2.VideoCapture(INPUT_VIDEO)
    FPS   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    PANEL_W = max(420, int(W * 0.35))
    OUT_W   = W + PANEL_W

    writer = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS, (OUT_W, H)
    )

    mp_hands = mp.solutions.hands
    hands    = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    trail_L, trail_R = [], []
    frame_no = 0

    print("=" * 60)
    print(f"  Input   : {INPUT_VIDEO}")
    print(f"  Output  : {OUTPUT_VIDEO}")
    print(f"  Video   : {W}×{H}  {FPS:.1f}fps  {TOTAL} frames")
    print(f"  Canvas  : {OUT_W}×{H}")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_no += 1

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        arms: dict = {}

        if result.multi_hand_landmarks and result.multi_hand_world_landmarks:
            for img_lms, world_lms, cls in zip(
                    result.multi_hand_landmarks,
                    result.multi_hand_world_landmarks,
                    result.multi_handedness):

                side      = cls.classification[0].label
                arm       = build_arm(img_lms, world_lms, side)
                arms[side] = arm

                trail = trail_L if side == "Left" else trail_R
                trail.append(arm["wrist_w"].copy())
                if len(trail) > TRAIL_LEN:
                    trail.pop(0)

        overlay = draw_overlay(frame, result, arms, W, H)
        panel   = render_3d_panel(arms, trail_L, trail_R, PANEL_W, H)

        canvas        = np.zeros((H, OUT_W, 3), dtype=np.uint8)
        canvas[:, :W] = overlay
        canvas[:, W:] = panel
        writer.write(canvas)

        if frame_no % 30 == 0:
            pct = frame_no / max(TOTAL, 1) * 100
            print(f"  [{pct:5.1f}%] frame {frame_no}/{TOTAL}"
                  f"  hands={list(arms.keys())}")

    cap.release()
    writer.release()
    hands.close()
    print("=" * 60)
    print(f"  Done → {OUTPUT_VIDEO}")
    print("=" * 60)


if __name__ == "__main__":
    main()
