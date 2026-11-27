import cv2
import numpy as np

rgb = cv2.imread("masked_rgb_000713_row3.jpg")
depth = cv2.imread("depth_000713_row3.png", cv2.IMREAD_UNCHANGED)

# rango norm en mm
MIN_DEPTH = 100
MAX_DEPTH = 1500

valid = depth > 0
clipped = np.clip(depth, MIN_DEPTH, MAX_DEPTH)

values = 1 + (clipped - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH) * 254

normalized = np.zeros(depth.shape, dtype=np.uint8)
normalized[valid] = np.rint(values[valid]).astype(np.uint8)

rgb[:, :, 0] = normalized

cv2.imwrite("rgd_000001_row3.png", rgb)