import json
import numpy as np

with open("keypoints2.json") as f:
    data = json.load(f)

data = np.array(data)

np.save("keypoints2.npy", data)

print("Saved keypoints2.npy")