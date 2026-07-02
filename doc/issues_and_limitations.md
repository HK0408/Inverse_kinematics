# Issues & Limitations

This document outlines the core issues and limitations faced during the development of this Inverse Kinematics (IK) and 3D Pose Reconstruction project. The primary goal was to take monocular RGB video and reconstruct realistic 3D human pose by merging 2D keypoints with a monocular depth estimator.

## 1. Monocular Depth Scale Ambiguity
The pipeline uses **MiDaS** for Monocular Depth Estimation. While MiDaS is excellent at inferring relative depth (which object is in front of which), it lacks scale awareness (it does not know metric distance in meters). 
- **The Issue**: Because the depth map provides relative normalized values `(0 to 1)` rather than physical distance, aligning the 2D keypoints (X, Y) with the MiDaS depth (Z) creates a heavily distorted 3D space. 
- **The Result**: Joints often appear to float, arms stretch unnaturally, or the overall depth fluctuates rapidly from frame to frame (Z-jitter) because the scale dynamically changes based on the scene's composition.

## 2. Inadequate Analytical IK for Human Bodies
The scripts (such as `ik_final.py` and `ik5.py`) attempt to use an analytical Inverse Kinematics algorithm to position joints (like the elbow) given a shoulder and a wrist target.
- **The Issue**: A simple 2-bone analytical IK solver works for robotic arms with fixed joint constraints, but human joints (especially shoulders and wrists) have complex, coupled degrees of freedom (e.g., the shoulder is a ball-and-socket joint, not a simple hinge).
- **The Result**: The solver often bends joints in anatomically incorrect ways (e.g., elbows bending backwards) because it lacks physiological joint limits (angle constraints, collision detection, and resting poses).

## 3. Disconnected Hand & Body Models
The project tries to use MediaPipe Pose and MediaPipe Hands in tandem or individually (e.g., in `cortex.py`). 
- **The Issue**: Hand keypoints and body keypoints are tracked in different relative coordinate frames by MediaPipe. When lifted to 3D using MiDaS depth, anchoring the hands correctly to the wrist joints of the body model becomes extremely difficult.
- **The Result**: Hands often appear disconnected from the main body skeleton or jitter independently of the arm movements.

## 4. One-Euro Filter Tuning
While a One-Euro Filter was implemented (in `cortex.py`) to reduce jitter, tuning it for both fast, precise movements (like hands waving) and stable, slow depth changes is contradictory.
- **The Issue**: High smoothing on the Z-axis mitigates MiDaS noise but introduces severe lag. Low smoothing creates high-frequency jitter.

## Future Recommendations
To build a more robust system:
1. Replace the MiDaS + Analytical IK approach with a dedicated 3D Pose Estimation neural network (such as **VideoPose3D**, **CLIFF**, or **HybrIK**) which outputs 3D joint coordinates directly.
2. If IK must be used, implement a Full-Body IK solver (e.g., **Jacobian Inverse** or **FABRIK**) with strict anatomical constraints and a proper skeletal hierarchy.
