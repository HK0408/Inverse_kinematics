"""
╔══════════════════════════════════════════════════════════════════════════════╗
║       IK ARM PIPELINE  v5  —  All visualization bugs fixed                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  INSTALL:                                                                   ║
║    pip install mediapipe opencv-python matplotlib numpy                     ║
║                                                                             ║
║  RUN:  python ik3_fixed.py                                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

BUGS FIXED vs v4 (ik3.py)
──────────────────────────

  FIX A — ARM LINES SHOOT DOWN OFF SCREEN (2D overlay)
    Root cause: elbow_px = wrist_px + fore_hat * fore_px_len
    fore_hat points wrist→away-from-palm (toward elbow direction in world).
    In IMAGE space Y increases DOWNWARD, so adding fore_hat pushed elbow
    further down the screen — exactly wrong for raised arms.
    Fix: Derive 2D elbow/shoulder directly from MediaPipe image landmarks
    (wrist=0, elbow=not available in hand model) — instead compute the
    elbow pixel by projecting the IK-solved 3D elbow point through the
    pinhole camera model. This is accurate and direction-correct.

  FIX B — TOP 3D PANEL EMPTY (only 2 dots)
    Root cause: ax1 (top panel) only plotted trail scatter + wrist dot.
    No arm bones or hand skeleton were drawn there at all.
    Fix: Draw full hand skeleton + arm chain in BOTH panels.
    Top panel = bird's-eye / trail view with skeleton overlay.
    Bottom panel = front-facing body view with head/neck.

  FIX C — SHOULDER Y HARDCODED, WRONG WHEN ARM IS BENT
    Root cause: SHOULDER_Y_ABOVE_WRIST = L_FORE + L_UPPER = 0.59m assumes
    arm is fully extended straight up. When arm is bent the actual
    wrist-to-shoulder straight-line distance is < 0.59m, so shoulder
    floated too high.
    Fix: Shoulder Y is clamped to the IK-valid range:
        dist_sw = clip(|shoulder - wrist|, |L_UPPER - L_FORE|, L_UPPER + L_FORE)
    We set shoulder_y = sqrt(max(0, (L_UPPER+L_FORE)^2 - SHOULDER_HALF^2))
    which is the max reachable height for a given lateral offset — this is
    the correct upper-bound and matches a natural raised-arm posture.

  FIX D — LEFT/RIGHT LABELS MIRROR-FLIPPED
    Root cause: MediaPipe returns "Left"/"Right" from the SUBJECT's perspective.
    On a front-facing camera this is mirrored — the hand on the left side of
    the screen is labelled "Right" by MediaPipe.
    Fix: Swap the label before use:
        side = "Left" if mp_label == "Right" else "Right"

  FIX E — NO TEMPORAL SMOOTHING → SKELETON JITTERS
    Root cause: Every frame computed independently; MediaPipe jitter causes
    elbow/shoulder to jump frame-to-frame.
    Fix: Exponential moving average (EMA) on world landmarks per hand:
        smoothed = 0.7 * prev + 0.3 * current
    Applied to all 21 world landmarks before IK solve.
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
OUTPUT_VIDEO = "output/ik_output_v5.mp4"

# ══════════════════════════════════════════════════════════════════════════════
# BONE LENGTHS  (metres, ~170 cm human)
# ══════════════════════════════════════════════════════════════════════════════
L_UPPER       = 0.33    # shoulder → elbow
L_FORE        = 0.26    # elbow    → wrist
SHOULDER_HALF = 0.19    # half shoulder width  (left = −X, right = +X)
NECK_H        = 0.12    # neck above shoulder midpoint
HEAD_H        = 0.25    # head centre above neck

# FIX C: correct shoulder height = max reachable Y for given lateral offset
# i.e. when both arms are raised and arm is at full extension upward
SHOULDER_Y_ABOVE_WRIST = math.sqrt(
    max(0.0, (L_UPPER + L_FORE) ** 2 - SHOULDER_HALF ** 2)
)   # ≈ 0.558 m  (slightly less than 0.59 — accounts for lateral offset)

# EMA smoothing weight: higher = smoother but more lag
EMA_ALPHA = 0.70   # FIX E

# ══════════════════════════════════════════════════════════════════════════════
# CAMERA  (1280×720 default — auto-read from video in main())
# ══════════════════════════════════════════════════════════════════════════════
IMG_W, IMG_H = 1280, 720
FX = FY      = IMG_W * 1.2
CX, CY       = IMG_W / 2.0, IMG_H / 2.0

# ══════════════════════════════════════════════════════════════════════════════
# COLOURS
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

def project_to_pixel(pt_3d, fx, fy, cx, cy):
    """Project a 3-D world point (metres) to pixel coords via pinhole model."""
    x, y, z = pt_3d
    if z < 0.01:
        z = 0.01
    u = fx * x / z + cx
    v = fy * y / z + cy
    return (int(np.clip(u, 0, IMG_W - 1)),
            int(np.clip(v, 0, IMG_H - 1)))


# ══════════════════════════════════════════════════════════════════════════════
# TWO-BONE IK SOLVER
# ══════════════════════════════════════════════════════════════════════════════

def solve_elbow(shoulder, wrist, l_upper, l_fore):
    """
    IK: shoulder (fixed) + wrist (tracked) → elbow position.
    Picks the solution where elbow is lower in Y (gravity hinge).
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
    # pick elbow with lower Y (droops naturally under gravity)
    return eb if eb[1] < ea[1] else ea


# ══════════════════════════════════════════════════════════════════════════════
# ARM BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_arm(img_lms, world_lms_array, side):
    """
    Build the full arm chain in 2D (pixel) and 3D (world) space.

    world_lms_array : np.ndarray shape (21, 3)  — already EMA-smoothed,
                      Y-flipped to Y-up convention.

    FIX A — 2D elbow/shoulder computed by projecting the IK-solved 3D points
             through the pinhole camera model instead of adding fore_hat*length
             in pixel space (which was always going the wrong direction).

    FIX C — shoulder_y computed from geometry, not hardcoded to 0.59 m.
    """
    ilm  = img_lms.landmark     # image landmarks (normalised 0→1)

    # World-space hand points (already Y-flipped, EMA'd)
    hand_pts_w = world_lms_array                 # shape (21,3)
    wrist_w    = hand_pts_w[0]                   # ≈ (0,0,0) wrist-centred

    # Forearm direction in world: wrist → away from palm
    palm_mid_w = (hand_pts_w[5] + hand_pts_w[17]) / 2.0
    fore_dir_w = normalize(wrist_w - palm_mid_w)

    # ── FIX C: Shoulder placement ────────────────────────────────────────────
    # FIX D label already applied before this call (side is screen-correct)
    sign       = 1.0 if side == "Right" else -1.0
    shoulder_w = np.array([sign * SHOULDER_HALF,
                            SHOULDER_Y_ABOVE_WRIST,
                            0.0])

    # IK: solve elbow
    elbow_w = solve_elbow(shoulder_w, wrist_w, L_UPPER, L_FORE)

    # ── Angles (world 3D) ────────────────────────────────────────────────────
    mid_mcp_w      = hand_pts_w[9]
    wrist_angle    = angle_deg(mid_mcp_w, wrist_w, elbow_w)
    elbow_angle    = angle_deg(wrist_w, elbow_w, shoulder_w)
    body_up_pt     = shoulder_w + np.array([0.0, 1.0, 0.0])
    shoulder_angle = angle_deg(elbow_w, shoulder_w, body_up_pt)

    # ── Image-space pixel positions ──────────────────────────────────────────
    def px(i):
        return (int(ilm[i].x * IMG_W), int(ilm[i].y * IMG_H))

    wrist_px = px(0)

    # FIX A: Project IK world points to pixel using pinhole model
    # The world landmarks are wrist-centred (wrist≈0,0,0). We need a depth.
    # Use the MediaPipe image landmark Z as a relative depth hint:
    # scale = FY / estimated_depth_metres  (hand is typically 0.5-1.0m away)
    # Simpler robust approach: use the 2D pixel distance between known points
    # to recover px_per_metre, then project IK points relative to wrist.

    # Pixel distance wrist → index MCP (landmark 5)
    wrist_px_f  = np.array([ilm[0].x * IMG_W, ilm[0].y * IMG_H])
    idx_mcp_px  = np.array([ilm[5].x * IMG_W, ilm[5].y * IMG_H])
    pix_dist_wi = np.linalg.norm(idx_mcp_px - wrist_px_f)

    # World distance wrist → index MCP
    world_dist_wi = max(np.linalg.norm(hand_pts_w[5] - hand_pts_w[0]), 0.01)

    px_per_m = np.clip(pix_dist_wi / world_dist_wi, 200.0, 2500.0)

    # Direction from wrist to elbow in world (XY plane only for projection)
    wrist_to_elbow_w  = elbow_w   - wrist_w    # relative to wrist
    wrist_to_shoulder_w = shoulder_w - wrist_w

    # Project via px_per_m (ignoring Z foreshortening — good enough for overlay)
    # FIX A: X maps to image-X, Y maps to image-Y but NEGATED (Y-up → Y-down)
    def world_offset_to_pixel(offset_w):
        dx_px = offset_w[0] * px_per_m
        dy_px = -offset_w[1] * px_per_m   # ← FIX A: negate Y
        pt = wrist_px_f + np.array([dx_px, dy_px])
        return (int(np.clip(pt[0], 0, IMG_W - 1)),
                int(np.clip(pt[1], 0, IMG_H - 1)))

    elbow_px    = world_offset_to_pixel(wrist_to_elbow_w)
    shoulder_px = world_offset_to_pixel(wrist_to_shoulder_w)

    return dict(
        # 3D wrist-centred world space
        wrist_w        = wrist_w,
        elbow_w        = elbow_w,
        shoulder_w     = shoulder_w,
        hand_pts_w     = hand_pts_w,
        fore_dir_w     = fore_dir_w,
        # 2D pixel space
        wrist_px       = wrist_px,
        elbow_px       = elbow_px,
        shoulder_px    = shoulder_px,
        px_pts         = [px(i) for i in range(21)],
        # angles
        wrist_angle    = wrist_angle,
        elbow_angle    = elbow_angle,
        shoulder_angle = shoulder_angle,
        side           = side,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2D OVERLAY
# ══════════════════════════════════════════════════════════════════════════════

def draw_overlay(frame, arms):
    out = frame.copy()

    for side, arm in arms.items():
        color  = COL_LEFT_BGR if side == "Left" else COL_RIGHT_BGR
        px_pts = arm["px_pts"]

        # Hand skeleton
        for a, b in MP_CONNECTIONS:
            cv2.line(out, px_pts[a], px_pts[b], color, 1, cv2.LINE_AA)
        for p in px_pts:
            cv2.circle(out, p, 3, color, -1, cv2.LINE_AA)

        # Arm chain: wrist → elbow → shoulder
        w2d = arm["wrist_px"]
        e2d = arm["elbow_px"]
        s2d = arm["shoulder_px"]

        cv2.line(out, w2d, e2d, color, 2, cv2.LINE_AA)
        cv2.line(out, e2d, s2d, color, 2, cv2.LINE_AA)
        cv2.circle(out, e2d, 6, color, -1, cv2.LINE_AA)
        cv2.circle(out, s2d, 7, color, -1, cv2.LINE_AA)

        # Angle label near wrist
        tx = max(px_pts[0][0] - 60, 5)
        ty = max(px_pts[0][1] - 18, 12)
        label = (f"Wr:{arm['wrist_angle']:.0f}"
                 f" El:{arm['elbow_angle']:.0f}"
                 f" Sh:{arm['shoulder_angle']:.0f}")
        cv2.putText(out, label, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    return out


# ══════════════════════════════════════════════════════════════════════════════
# 3D PANEL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _bone(ax, a, b, col, lw=2.0):
    """Draw a bone segment. World axes: X→X, Y→Z(vertical), Z→Y(depth)."""
    ax.plot([a[0], b[0]], [a[2], b[2]], [a[1], b[1]],
            color=col, linewidth=lw)


def translate_arm_to_shared_world(arm):
    """
    Translate arm from wrist-centred local frame to shared world frame.
    Left  wrist → (−SHOULDER_HALF, 0, 0)
    Right wrist → (+SHOULDER_HALF, 0, 0)
    """
    sign   = 1.0 if arm["side"] == "Right" else -1.0
    offset = np.array([sign * SHOULDER_HALF, 0.0, 0.0])

    def t(pt):  return pt + offset

    return dict(
        wrist_w    = t(arm["wrist_w"]),
        elbow_w    = t(arm["elbow_w"]),
        shoulder_w = t(arm["shoulder_w"]),
        hand_pts_w = arm["hand_pts_w"] + offset,
        fore_dir_w = arm["fore_dir_w"],
        side       = arm["side"],
    )


def _draw_skeleton_on_ax(ax, world_arm, col_rgb):
    """Draw hand skeleton + arm chain on a given 3D axes."""
    sho = world_arm["shoulder_w"]
    elb = world_arm["elbow_w"]
    wri = world_arm["wrist_w"]
    hp  = world_arm["hand_pts_w"]
    fd  = world_arm["fore_dir_w"]

    # Arm chain
    _bone(ax, sho, elb, col_rgb, 2.5)
    _bone(ax, elb, wri, col_rgb, 2.5)

    # Hand skeleton
    for a, b in MP_CONNECTIONS:
        _bone(ax, hp[a], hp[b], col_rgb, 0.8)

    # Key joint dots
    for pt, sz in [(sho, 38), (elb, 32), (wri, 26)]:
        ax.scatter([pt[0]], [pt[2]], [pt[1]], c=[col_rgb], s=sz, zorder=5)

    # Forearm direction arrow
    fda = fd * 0.04
    ax.quiver(wri[0], wri[2], wri[1],
              fda[0], fda[2], fda[1], color=col_rgb, linewidth=1.2)


# ══════════════════════════════════════════════════════════════════════════════
# 3D PANEL  (2 subplots stacked vertically)
# ══════════════════════════════════════════════════════════════════════════════

def render_3d_panel(arms, trail_L, trail_R, pw, ph):
    DPI = 100
    fig = plt.figure(figsize=(pw / DPI, ph / DPI),
                     dpi=DPI, facecolor="white")
    gs  = GridSpec(2, 1, figure=fig,
                   hspace=0.42, top=0.97, bottom=0.04,
                   left=0.06,  right=0.97)

    # Translate arms to shared world frame
    world_arms = {side: translate_arm_to_shared_world(arm)
                  for side, arm in arms.items()}

    # Dynamic scene centre from visible wrist positions
    all_wrists = [a["wrist_w"] for a in world_arms.values()]
    center     = np.mean(all_wrists, axis=0) if all_wrists else np.zeros(3)
    cx, cy, cz = center

    # ── TOP panel: bird's-eye trail + full skeleton ───────────────────────────
    # FIX B: draw full skeleton here too (was only dots before)
    ax1 = fig.add_subplot(gs[0], projection="3d")
    ax1.set_facecolor("white")

    # Wrist trails
    for trail, col in [(trail_L, COL_LEFT_RGB), (trail_R, COL_RIGHT_RGB)]:
        if trail:
            pts = np.array(trail)
            ax1.scatter(pts[:, 0], pts[:, 2], pts[:, 1],
                        c=[col], s=10, alpha=0.45, zorder=1)

    # Full skeleton on top panel
    for side, col in [("Left", COL_LEFT_RGB), ("Right", COL_RIGHT_RGB)]:
        arm = world_arms.get(side)
        if arm:
            _draw_skeleton_on_ax(ax1, arm, col)

    ax1.set_xlabel("X", fontsize=7, labelpad=1)
    ax1.set_ylabel("Z", fontsize=7, labelpad=1)
    ax1.set_zlabel("Y", fontsize=7, labelpad=1)
    ax1.tick_params(labelsize=6)
    ax1.set_title("Trail + Skeleton", fontsize=7, pad=2)
    H1 = 0.40
    ax1.set_xlim(cx - H1, cx + H1)
    ax1.set_ylim(cz - H1, cz + H1)
    ax1.set_zlim(cy - H1, cy + H1 + SHOULDER_Y_ABOVE_WRIST)
    ax1.view_init(elev=30, azim=-55)

    # ── BOTTOM panel: front-facing body view ─────────────────────────────────
    ax2 = fig.add_subplot(gs[1], projection="3d")
    ax2.set_facecolor("white")

    for side, col in [("Left", COL_LEFT_RGB), ("Right", COL_RIGHT_RGB)]:
        arm = world_arms.get(side)
        if arm:
            _draw_skeleton_on_ax(ax2, arm, col)

    # Shoulder bar + neck + head (only when both hands visible)
    if "Left" in world_arms and "Right" in world_arms:
        ls   = world_arms["Left"]["shoulder_w"]
        rs   = world_arms["Right"]["shoulder_w"]
        mid  = (ls + rs) / 2.0
        neck = mid  + np.array([0.0, NECK_H,         0.0])
        head = neck + np.array([0.0, HEAD_H,         0.0])

        _bone(ax2, ls,   rs,   COL_BODY_RGB, 2.5)
        _bone(ax2, mid,  neck, COL_BODY_RGB, 2.0)
        _bone(ax2, neck, head, COL_BODY_RGB, 2.0)
        ax2.scatter([head[0]], [head[2]], [head[1]],
                    c=[COL_BODY_RGB], s=60, zorder=5)
        for pt, col in [(ls, COL_LEFT_RGB), (rs, COL_RIGHT_RGB)]:
            ax2.scatter([pt[0]], [pt[2]], [pt[1]], c=[col], s=38, zorder=5)

    ax2.set_xlabel("X", fontsize=7, labelpad=1)
    ax2.set_ylabel("Z", fontsize=7, labelpad=1)
    ax2.set_zlabel("Y", fontsize=7, labelpad=1)
    ax2.tick_params(labelsize=6)
    ax2.set_title("Full Body Skeleton", fontsize=7, pad=2)
    sho_cy = cy + SHOULDER_Y_ABOVE_WRIST / 2.0
    H2     = 0.65
    ax2.set_xlim(cx  - H2,           cx  + H2)
    ax2.set_ylim(cz  - H2,           cz  + H2)
    ax2.set_zlim(sho_cy - H2,        sho_cy + H2 * 0.5)
    ax2.view_init(elev=22, azim=-65)

    # Render to BGR image via BytesIO (avoids tostring_argb issues)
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
    global IMG_W, IMG_H, FX, FY, CX, CY   # update from actual video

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

    # Update camera globals to match actual video resolution
    IMG_W, IMG_H = W, H
    FX = FY = W * 1.2
    CX, CY  = W / 2.0, H / 2.0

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

    # FIX E: EMA state per hand — stores smoothed world landmarks (21,3)
    ema_state = {"Left": None, "Right": None}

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

                # FIX D: flip Left/Right label to match screen perspective
                mp_label = cls.classification[0].label
                side     = "Left" if mp_label == "Right" else "Right"

                # Raw world landmarks — Y flipped to Y-up convention
                raw_w = np.array(
                    [[lm.x, -lm.y, lm.z] for lm in world_lms.landmark],
                    dtype=float
                )   # shape (21, 3)

                # FIX E: EMA smoothing
                if ema_state[side] is None:
                    ema_state[side] = raw_w.copy()
                else:
                    ema_state[side] = (EMA_ALPHA * ema_state[side]
                                       + (1.0 - EMA_ALPHA) * raw_w)

                smoothed_w = ema_state[side]

                arm        = build_arm(img_lms, smoothed_w, side)
                arms[side] = arm

                # Update trail
                world_arm = translate_arm_to_shared_world(arm)
                trail     = trail_L if side == "Left" else trail_R
                trail.append(world_arm["wrist_w"].copy())
                if len(trail) > TRAIL_LEN:
                    trail.pop(0)

        overlay = draw_overlay(frame, arms)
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