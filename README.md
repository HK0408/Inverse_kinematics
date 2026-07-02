# Inverse Kinematics (IK) & 3D Pose Reconstruction

This repository contains tools and scripts for extracting 2D human poses from video files, predicting depth, and reconstructing 3D skeletal poses using an analytical Inverse Kinematics approach. It uses **MediaPipe Hands/Pose** for 2D keypoint extraction and **MiDaS** for Monocular Depth Estimation.

## Directory Structure

- `input/`: Contains input videos to be processed.
- `output/`: Generated `.mp4` visualizations, keypoints `.json`, and `.npy` files.
- `doc/`: Contains issues, limitations, and project documentation.
- `VideoPose3D/`: External tool/directory for 3D pose lifting capabilities.

## Setup

1. Make sure you have python 3.8+ installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Place an input video inside `input/` (e.g., `input/lunch.mp4`) and run the desired script. The results will be automatically saved in the `output/` directory.

- **`ik_final.py` / `ik5.py` / `ik_depth_v5.py`**: Various iterations of Inverse Kinematics algorithms attempting to combine MediaPipe and MiDaS.
- **`cortex.py`**: A definitive Cortex-style 3D hand visualization script.
- **`extract_keypoints.py`**: Extracts MediaPipe keypoints into JSON/NumPy formats.
- **`viz.py` / `generate_4section_viz.py`**: Visualization tools.

## Known Limitations

Please see the [doc/issues_and_limitations.md](doc/issues_and_limitations.md) file for more information regarding current algorithmic limitations.
