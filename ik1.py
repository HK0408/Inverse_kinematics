#!/usr/bin/env python3
"""
Generate comprehensive 4-section visualization:
1. Original video
2. MediaPipe hand overlay with connections
3. Depth values overlaid on hands
4. 3D matplotlib visualization of hand tracking  (TF-depth refined 3-D positions)

Depth back-end: MiDaS v2.1 Small via TensorFlow Hub (replaces PyTorch/MiDaS).
The TF depth map is used ONLY in Section 4 to refine the Z-coordinate of every
hand joint before plotting, giving a more accurate 3-D skeleton.
"""

import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 – registers 3d projection
from scipy.spatial.transform import Rotation as R
import os

# ── TensorFlow depth engine ────────────────────────────────────────────────
import tensorflow as tf
import tensorflow_hub as hub

print("Loading TF MiDaS depth model from TF Hub …")
_TF_DEPTH_MODEL = hub.load(
    "https://tfhub.dev/intel/midas/v2_1_small/1"   # MiDaS v2.1 Small, TF SavedModel
)
print("✓ TF depth model ready")

# Input size expected by MiDaS v2.1 Small
_MIDAS_INPUT_H = 256
_MIDAS_INPUT_W = 256


def tf_get_depth(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Run MiDaS v2.1 Small (TF Hub) on a BGR frame.

    Returns
    -------
    depth : np.ndarray  float32, same H×W as input frame, values in [0, 1]
            where 0 = far and 1 = close  (inverse-depth convention, same as
            the MiDaS PyTorch version used in ik5.py).
    """
    h, w = frame_bgr.shape[:2]

    # Pre-process: BGR → RGB, resize, normalise to [0,1], add batch dim
    rgb   = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (_MIDAS_INPUT_W, _MIDAS_INPUT_H)).astype(np.float32) / 255.0
    inp   = tf.constant(resized[np.newaxis])          # shape (1, 256, 256, 3)

    # Inference
    raw = _TF_DEPTH_MODEL(inp)                        # shape (1, 256, 256) or (1,1,256,256)
    raw = tf.squeeze(raw).numpy()                     # → (256, 256)

    # Normalise to [0, 1]  (higher = closer, matching ik5.py convention)
    dmin, dmax = raw.min(), raw.max()
    if dmax - dmin > 1e-6:
        raw = (raw - dmin) / (dmax - dmin)
    else:
        raw = np.zeros_like(raw)

    # Resize back to original frame resolution
    depth = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
    return depth.astype(np.float32)

# Head-stability defaults (tunable)
HEAD_STABILITY_WINDOW  = 3      # frames
HEAD_ROT_THRESH_DEG    = 5.0    # degrees

# ── MediaPipe hand connections (21 landmarks) ──────────────────────────────
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm
    (5, 9), (9, 13), (13, 17),
]

# Finger chains for clean skeleton lines (tip→wrist order reversed = wrist→tip)
FINGER_CHAINS = [
    [0, 1, 2, 3, 4],        # Thumb
    [0, 5, 6, 7, 8],        # Index
    [0, 9, 10, 11, 12],     # Middle
    [0, 13, 14, 15, 16],    # Ring
    [0, 17, 18, 19, 20],    # Pinky
    [5, 9, 13, 17],         # Palm arch
]


# ══════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════

def load_data():
    print("Loading JSON data...")
    with open('keypoints3.json') as f:
        data = json.load(f)

    frames_data       = data['frames']
    camera_intrinsics = data['camera_intrinsics']
    print(f"Loaded {len(frames_data)} frames")
    print(f"Camera intrinsics: fx={camera_intrinsics['fx']}, "
          f"fy={camera_intrinsics['fy']}, cx={camera_intrinsics['cx']}, cy={camera_intrinsics['cy']}")

    print("Loading video...")
    cap = cv2.VideoCapture('input/lunch.mp4')
    if not cap.isOpened():
        raise ValueError("Cannot open video file")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {width}x{height} @ {fps} fps")

    return frames_data, cap, fps, width, height, camera_intrinsics


# ══════════════════════════════════════════════════════════════════
# SECTION 1 – original frame
# ══════════════════════════════════════════════════════════════════

def create_section1(frame):
    return frame.copy()


# ══════════════════════════════════════════════════════════════════
# SECTION 2 – MediaPipe 2-D overlay
# ══════════════════════════════════════════════════════════════════

def draw_hand_landmarks(img, hand_data, color, camera_intrinsics, draw_depth=False):
    if not hand_data['joints'] or hand_data['confidence'] == 0:
        return img

    landmarks_3d = hand_data['joints']

    if 'joints_2d' in hand_data and hand_data['joints_2d']:
        landmarks_2d = [(int(x), int(y)) for x, y in hand_data['joints_2d']]
    else:
        fx = camera_intrinsics['fx']
        fy = camera_intrinsics['fy']
        cx = camera_intrinsics['cx']
        cy = camera_intrinsics['cy']
        landmarks_2d = []
        for joint_3d in landmarks_3d:
            x_3d, y_3d, z_3d = joint_3d
            if z_3d > 0:
                x_px = int(x_3d * fx / z_3d + cx)
                y_px = int(y_3d * fy / z_3d + cy)
            else:
                x_px, y_px = int(cx), int(cy)
            x_px = max(0, min(img.shape[1] - 1, x_px))
            y_px = max(0, min(img.shape[0] - 1, y_px))
            landmarks_2d.append((x_px, y_px))

    for s, e in HAND_CONNECTIONS:
        if s < len(landmarks_2d) and e < len(landmarks_2d):
            cv2.line(img, landmarks_2d[s], landmarks_2d[e], color, 2)

    for idx, (x, y) in enumerate(landmarks_2d):
        cv2.circle(img, (x, y), 4, color, -1)
        cv2.circle(img, (x, y), 5, (255, 255, 255), 1)
        if draw_depth and idx < len(landmarks_3d):
            depth_text = f"{landmarks_3d[idx][2]*1000:.0f}mm"
            cv2.putText(img, depth_text, (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    return img


def create_section2(frame, frame_data, camera_intrinsics):
    overlay = frame.copy()
    if frame_data['hands']['left']['joints']:
        overlay = draw_hand_landmarks(overlay, frame_data['hands']['left'],
                                      (0, 0, 255), camera_intrinsics)
    if frame_data['hands']['right']['joints']:
        overlay = draw_hand_landmarks(overlay, frame_data['hands']['right'],
                                      (255, 0, 0), camera_intrinsics)
    cv2.putText(overlay, "MediaPipe Hand Tracking", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if frame_data['hands']['left']['confidence'] > 0:
        cv2.putText(overlay, f"L: {frame_data['hands']['left']['confidence']:.2f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if frame_data['hands']['right']['confidence'] > 0:
        cv2.putText(overlay, f"R: {frame_data['hands']['right']['confidence']:.2f}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    return overlay


# ══════════════════════════════════════════════════════════════════
# SECTION 3 – wrist-depth overlay
# ══════════════════════════════════════════════════════════════════

def create_section3(frame, frame_data, camera_intrinsics):
    overlay = frame.copy()
    if frame_data['hands']['left']['joints']:
        overlay = draw_hand_landmarks(overlay, frame_data['hands']['left'],
                                      (0, 0, 255), camera_intrinsics, draw_depth=False)
    if frame_data['hands']['right']['joints']:
        overlay = draw_hand_landmarks(overlay, frame_data['hands']['right'],
                                      (255, 0, 0), camera_intrinsics, draw_depth=False)

    for hand_key, color in [('left', (0, 0, 255)), ('right', (255, 0, 0))]:
        hand = frame_data['hands'][hand_key]
        if hand and hand.get('joints') and hand.get('joints_2d'):
            try:
                wrist_3d = hand['joints'][0]
                wrist_px = hand['joints_2d'][0]
                depth_text = f"{wrist_3d[2]*1000:.0f}mm"
                x_px, y_px = int(wrist_px[0]), int(wrist_px[1])
                text_pos = (x_px + 8, y_px - 8)
                (tw, th), _ = cv2.getTextSize(depth_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(overlay,
                              (text_pos[0]-4, text_pos[1]-th-4),
                              (text_pos[0]+tw+4, text_pos[1]+4), (0, 0, 0), -1)
                cv2.putText(overlay, depth_text, text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            except Exception:
                pass
    return overlay


# ══════════════════════════════════════════════════════════════════
# SECTION 4 – proper 3-D skeleton (ik5.py style)  ← FIXED
# ══════════════════════════════════════════════════════════════════

def _fig_to_bgr(fig, target_w, target_h):
    """
    Render a matplotlib Figure to a BGR numpy array.
    Uses the ARGB buffer trick from ik5.py – works on every backend/platform.
    """
    fig.canvas.draw()
    buf  = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
    cw, ch = fig.canvas.get_width_height()
    buf  = buf.reshape((ch, cw, 4))
    rgb  = buf[:, :, 1:4].copy()          # ARGB → RGB
    bgr  = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return cv2.resize(bgr, (target_w, target_h))


def _draw_skeleton_3d(ax, joints, bone_color, dot_color, label_prefix):
    """
    Draw all finger chains + palm as continuous 3-D polylines.
    joints : np.ndarray  shape (21, 3)
    """
    if len(joints) < 21:
        return

    for chain in FINGER_CHAINS:
        pts = joints[chain]                             # shape (k, 3)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                color=bone_color, linewidth=1.5, zorder=2)

    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
               c=dot_color, s=18, zorder=3, edgecolors='white', linewidths=0.4)

    wrist = joints[0]
    ax.text(wrist[0], wrist[1], wrist[2],
            f'  {label_prefix} {wrist[2]:.3f}m',
            fontsize=7, color=bone_color)


def _refine_joints_with_tf_depth(joints_3d: np.ndarray,
                                  joints_2d: list,
                                  depth_map: np.ndarray,
                                  frame_h: int,
                                  frame_w: int,
                                  camera_intrinsics: dict) -> np.ndarray:
    """
    Replace the Z-coordinate of each joint with a TF-depth-derived value.

    The JSON already contains metric Z from ARCore/MediaPipe.  Here we blend
    it with the relative MiDaS depth so that the 3-D skeleton better reflects
    the actual scene geometry visible in the current frame.

    Strategy
    --------
    - MiDaS gives relative (inverse) depth d ∈ [0,1].  We convert it to a
      scale-consistent metric depth using a per-frame linear fit anchored on
      the wrist joint (index 0), whose metric Z is trusted from ARCore.
    - All other joints get  Z_refined = alpha * d_joint + beta,
      where alpha, beta are fitted from the wrist anchor.
    - Blending weight 0.5 keeps the ARCore metric info while adding TF detail.
    """
    refined = joints_3d.copy()
    n = len(joints_3d)

    if joints_2d is None or len(joints_2d) < n:
        return refined                  # nothing to do

    fx = camera_intrinsics['fx']
    fy = camera_intrinsics['fy']

    # Sample TF depth at every 2-D pixel
    tf_depths = []
    for x_px, y_px in joints_2d[:n]:
        xi = int(np.clip(x_px, 0, frame_w - 1))
        yi = int(np.clip(y_px, 0, frame_h - 1))
        tf_depths.append(float(depth_map[yi, xi]))
    tf_depths = np.array(tf_depths, dtype=float)

    # Anchor: wrist (joint 0) has a reliable metric Z from ARCore
    z_wrist_metric = float(joints_3d[0, 2])
    d_wrist_tf     = tf_depths[0]

    if abs(d_wrist_tf) > 1e-6 and z_wrist_metric > 0:
        # Simple 1-anchor scale:  Z_metric ≈ alpha * d_tf
        alpha = z_wrist_metric / d_wrist_tf
        z_tf_metric = alpha * tf_depths          # shape (n,)

        # Blend: 50% ARCore + 50% TF
        blend = 0.5
        refined[:, 2] = (1 - blend) * joints_3d[:, 2] + blend * z_tf_metric

    return refined


def create_section4(frame_data, target_w, target_h,
                    show_hands=True,
                    depth_map=None,
                    frame_h=None, frame_w=None,
                    camera_intrinsics=None):
    """
    Section 4: 3-D skeleton graph rendered with pyplot,
    matching the visual style of ik5.py.
    When depth_map is provided (TF MiDaS output) the Z-coordinates of every
    joint are refined before plotting.
    """
    # ── collect hand data ──────────────────────────────────────────
    left_joints  = None
    right_joints = None

    if show_hands:
        if frame_data['hands']['left']['joints']:
            lj = np.array(frame_data['hands']['left']['joints'], dtype=float)
            if depth_map is not None and frame_h and frame_w and camera_intrinsics:
                lj = _refine_joints_with_tf_depth(
                    lj,
                    frame_data['hands']['left'].get('joints_2d'),
                    depth_map, frame_h, frame_w, camera_intrinsics)
            left_joints = lj

        if frame_data['hands']['right']['joints']:
            rj = np.array(frame_data['hands']['right']['joints'], dtype=float)
            if depth_map is not None and frame_h and frame_w and camera_intrinsics:
                rj = _refine_joints_with_tf_depth(
                    rj,
                    frame_data['hands']['right'].get('joints_2d'),
                    depth_map, frame_h, frame_w, camera_intrinsics)
            right_joints = rj

    # ── figure + axes (same inch/dpi approach as ik5.py) ──────────
    fig = plt.figure(figsize=(4, 4), dpi=100)
    ax  = fig.add_subplot(111, projection='3d')

    # ── view angle matching ik5.py ─────────────────────────────────
    ax.view_init(elev=20, azim=-60)

    # ── determine sensible axis limits ────────────────────────────
    all_pts = []
    if left_joints  is not None: all_pts.append(left_joints)
    if right_joints is not None: all_pts.append(right_joints)

    if all_pts:
        combined = np.vstack(all_pts)
        cx, cy, cz = combined.mean(axis=0)
        span = max(combined.ptp(axis=0).max() / 2.0, 0.15)   # at least 15 cm span
        ax.set_xlim(cx - span, cx + span)
        ax.set_ylim(cy - span, cy + span)
        ax.set_zlim(cz - span, cz + span)
    else:
        # Fall back to camera-centred view
        pose_matrix = np.array(frame_data['camera_pose_world'])
        cp = pose_matrix[:3, 3]
        span = 0.4
        ax.set_xlim(cp[0] - span, cp[0] + span)
        ax.set_ylim(cp[1] - span, cp[1] + span)
        ax.set_zlim(cp[2] - span, cp[2] + span)

    # ── draw coordinate axes (ik5.py style) ───────────────────────
    # Use the centre of the scene as origin for the axis arrows
    ox = ax.get_xlim()[0] + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.1
    oy = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.1
    oz = ax.get_zlim()[0]
    arrow_len = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.25
    ax.quiver(ox, oy, oz, arrow_len, 0, 0, color='r', linewidth=1.2)
    ax.quiver(ox, oy, oz, 0, arrow_len, 0, color='g', linewidth=1.2)
    ax.quiver(ox, oy, oz, 0, 0, arrow_len, color='b', linewidth=1.2)

    # ── camera / head dot ─────────────────────────────────────────
    pose_matrix = np.array(frame_data['camera_pose_world'])
    cam_pos = pose_matrix[:3, 3]
    ax.scatter([cam_pos[0]], [cam_pos[1]], [cam_pos[2]],
               c='lime', s=80, marker='o', label='Camera', zorder=4,
               edgecolors='white', linewidths=0.6)

    # ── skeleton(s) ───────────────────────────────────────────────
    if left_joints  is not None:
        _draw_skeleton_3d(ax, left_joints,  '#ff4444', '#ff4444', 'L')
    if right_joints is not None:
        _draw_skeleton_3d(ax, right_joints, '#4488ff', '#4488ff', 'R')

    if not show_hands:
        ax.text2D(0.5, 0.5, 'Head unstable\nhands hidden',
                  transform=ax.transAxes, ha='center', va='center',
                  fontsize=10, color='orange',
                  bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

    # ── labels / grid ─────────────────────────────────────────────
    ax.set_xlabel('X (m)', fontsize=7, labelpad=2)
    ax.set_ylabel('Y (m)', fontsize=7, labelpad=2)
    ax.set_zlabel('Z (m)', fontsize=7, labelpad=2)
    ax.set_title('Hand Tracking 3D  [TF Depth]', fontsize=9, pad=4)
    ax.tick_params(labelsize=6)
    ax.grid(True, alpha=0.25)
    ax.legend(loc='upper right', fontsize=7)

    # ── render to BGR image ───────────────────────────────────────
    return _fig_to_bgr(fig, target_w, target_h)


# ══════════════════════════════════════════════════════════════════
# HEAD-STABILITY HELPER
# ══════════════════════════════════════════════════════════════════

def is_head_stable(frames_data, idx,
                   window=HEAD_STABILITY_WINDOW,
                   rot_thresh_deg=HEAD_ROT_THRESH_DEG):
    start  = max(0, idx - window + 1)
    angles = []
    for i in range(start, idx + 1):
        fd = frames_data[i]
        if 'camera_orientation_fused' in fd:
            angles.append(np.asarray(fd['camera_orientation_fused'], dtype=float))
        elif 'imu_orientation' in fd:
            angles.append(np.asarray(fd['imu_orientation'], dtype=float))
        else:
            try:
                Rmat = np.array(fd['camera_pose_world'])[:3, :3]
                angles.append(R.from_matrix(Rmat).as_euler('xyz', degrees=False))
            except Exception:
                return False

    if len(angles) < 2:
        return False

    angles   = np.unwrap(np.asarray(angles), axis=0)
    diffs_deg = np.degrees(np.abs(np.diff(angles, axis=0)))
    return float(np.max(diffs_deg)) < float(rot_thresh_deg)


# ══════════════════════════════════════════════════════════════════
# COMBINE  4 sections → 2 × 2 grid
# ══════════════════════════════════════════════════════════════════

def combine_sections(sec1, sec2, sec3, sec4):
    h, w    = sec1.shape[:2]
    th, tw  = h // 2, w // 2

    def resize(img): return cv2.resize(img, (tw, th))

    s1, s2, s3, s4 = resize(sec1), resize(sec2), resize(sec3), resize(sec4)

    for img, label in [(s1, "1: Original Video"),
                       (s2, "2: Hand Tracking"),
                       (s3, "3: Depth Overlay"),
                       (s4, "4: 3D Viz [TF Depth]")]:
        cv2.putText(img, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return np.vstack([np.hstack([s1, s2]), np.hstack([s3, s4])])


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def generate_visualization():
    print("=" * 60)
    print("Generating 4-Section Comprehensive Visualization")
    print("=" * 60)

    frames_data, cap, fps, width, height, camera_intrinsics = load_data()

    os.makedirs('output', exist_ok=True)
    output_path = 'output/visualization_4section.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Section-4 target size = one quadrant of the output frame
    s4_w, s4_h = width // 2, height // 2

    print(f"\nProcessing {len(frames_data)} frames…")
    print("(TF depth runs on every frame — first frame may be slow due to XLA warm-up)\n")

    for idx, frame_data in enumerate(frames_data):
        ret, frame = cap.read()
        if not ret:
            print(f"Warning: Could not read frame {idx}")
            break

        section1 = create_section1(frame)
        section2 = create_section2(frame, frame_data, camera_intrinsics)
        section3 = create_section3(frame, frame_data, camera_intrinsics)

        # ── TF depth (used only by Section 4) ─────────────────────
        try:
            depth_map = tf_get_depth(frame)
        except Exception as e:
            print(f"  [warn] TF depth failed on frame {idx}: {e}")
            depth_map = None

        stable   = is_head_stable(frames_data, idx,
                                  window=HEAD_STABILITY_WINDOW,
                                  rot_thresh_deg=HEAD_ROT_THRESH_DEG)
        section4 = create_section4(
            frame_data, s4_w, s4_h,
            show_hands=stable,
            depth_map=depth_map,
            frame_h=frame.shape[0],
            frame_w=frame.shape[1],
            camera_intrinsics=camera_intrinsics,
        )

        final_frame = combine_sections(section1, section2, section3, section4)
        out.write(final_frame)

        if idx % 50 == 0:
            pct = (idx + 1) / len(frames_data) * 100
            print(f"  Progress: {idx+1}/{len(frames_data)} frames ({pct:.1f}%)")

    cap.release()
    out.release()

    print(f"\n✓ Video saved to: {output_path}")

    import subprocess
    r = subprocess.run(['ls', '-lh', output_path], capture_output=True, text=True)
    print(r.stdout)

    r2 = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                         'format=duration', '-of',
                         'default=noprint_wrappers=1:nokey=1', output_path],
                        capture_output=True, text=True)
    if r2.returncode == 0:
        print(f"Duration: {float(r2.stdout.strip()):.2f} seconds")

    print("\n" + "=" * 60)
    print("Visualization complete!")
    print("=" * 60)


if __name__ == "__main__":
    generate_visualization()