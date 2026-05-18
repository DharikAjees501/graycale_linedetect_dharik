import cv2
import numpy as np
import os

# ============================================================
# FOLDERS
# ============================================================
GROUND_TRUTH_DIR = "output_masks"

PREDICTED_DIR = "output_masks"
# ============================================================
# GET FILE LIST
# ============================================================

files = os.listdir(GROUND_TRUTH_DIR)

ious = []

# ============================================================
# PROCESS EACH IMAGE
# ============================================================

for file in files:

    gt_path = os.path.join(GROUND_TRUTH_DIR, file)

    pred_path = os.path.join(PREDICTED_DIR, file)

    # --------------------------------------------------------
    # LOAD IMAGES
    # --------------------------------------------------------

    gt = cv2.imread(gt_path, 0)

    pred = cv2.imread(pred_path, 0)

    # Skip missing images
    if gt is None or pred is None:
        print("Skipping:", file)
        continue

    # --------------------------------------------------------
    # CONVERT TO BINARY
    # --------------------------------------------------------

    gt = (gt > 0).astype(np.uint8)

    pred = (pred > 0).astype(np.uint8)

    # --------------------------------------------------------
    # INTERSECTION
    # --------------------------------------------------------

    intersection = np.logical_and(gt, pred).sum()

    # --------------------------------------------------------
    # UNION
    # --------------------------------------------------------

    union = np.logical_or(gt, pred).sum()

    # --------------------------------------------------------
    # IOU SCORE
    # --------------------------------------------------------

    if union == 0:
        iou = 0
    else:
        iou = intersection / union

    ious.append(iou)

    print(f"{file} --> IoU: {iou:.4f}")

# ============================================================
# FINAL RESULT
# ============================================================

mean_iou = np.mean(ious)

print("\n===================================")
print("Mean IoU:", round(mean_iou, 4))
print("===================================")