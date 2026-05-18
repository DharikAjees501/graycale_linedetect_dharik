import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET

# ============================================================
# PATHS
# ============================================================

XML_PATH = "grayscale/annotations.xml"

IMAGE_DIR = "grayscale/images"

OUTPUT_DIR = "output_masks"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LABEL COLORS
# ============================================================

LABEL_COLORS = {

    # ORANGE -> E
    "E(electricity line)": (0, 165, 255),

    # RED -> G
    "G(gas line)": (0, 0, 255),

    # BLUE -> W
    "W(water line)": (255, 0, 0),

    # PINK -> U
    "U": (255, 0, 255),

    # YELLOW -> X
    "X(fence line)": (0, 255, 255),

    # GREEN -> B
    "B ( Bell plants )": (0, 255, 0),

    # PURPLE -> Highway Fence
    "Highway_fence(X)": (128, 0, 255),

    # GRAY -> Unknown
    "Unknown_Utility": (180, 180, 180),

    "Telephone_Line": (120, 120, 120),

    "Existing_Water": (255, 128, 0),

    "existing_fence(X)": (255, 255, 255)
}

# ============================================================
# LABEL TEXT
# ============================================================

LABEL_TEXT = {

    "E(electricity line)": "E",

    "G(gas line)": "G",

    "W(water line)": "W",

    "U": "U",

    "X(fence line)": "X",

    "B ( Bell plants )": "B",

    "Highway_fence(X)": "HX",

    "Unknown_Utility": "UNK"
}

# ============================================================
# LOAD XML
# ============================================================

tree = ET.parse(XML_PATH)

root = tree.getroot()

print("XML Loaded Successfully")

# ============================================================
# IMAGE COUNTER
# ============================================================

image_counter = 0

# ============================================================
# PROCESS EACH IMAGE
# ============================================================

for image_tag in root.findall("image"):

    image_counter += 1

    image_name = image_tag.get("name")

    width = int(image_tag.get("width"))

    height = int(image_tag.get("height"))

    print(f"\nProcessing Image {image_counter}: {image_name}")

    # --------------------------------------------------------
    # CREATE BLACK BACKGROUND
    # --------------------------------------------------------

    mask = np.zeros((height, width, 3), dtype=np.uint8)

    # --------------------------------------------------------
    # READ POLYLINES
    # --------------------------------------------------------

    for polyline in image_tag.findall("polyline"):

        label = polyline.get("label").strip()

        points_str = polyline.get("points")

        print("Detected Label -->", repr(label))

        # ----------------------------------------------------
        # SKIP UNKNOWN LABELS
        # ----------------------------------------------------

        if label not in LABEL_COLORS:
            print("Skipped:", label)
            continue

        color = LABEL_COLORS[label]

        # ----------------------------------------------------
        # CONVERT POINTS
        # ----------------------------------------------------

        pts = []

        for point in points_str.split(";"):

            x, y = map(float, point.split(","))

            pts.append([int(x), int(y)])

        pts = np.array(pts, np.int32)

        # ----------------------------------------------------
        # DRAW UTILITY LINE
        # ----------------------------------------------------

        cv2.polylines(
    mask,
    [pts],
    isClosed=False,
    color=(255, 255, 255),   # WHITE LINE
    thickness=2
)

        # ----------------------------------------------------
        # PLACE LABELS ALONG LINE
        # ----------------------------------------------------

        if label in LABEL_TEXT:

            text_value = LABEL_TEXT[label]

            # More labels along line
            step = max(1, len(pts) // 8)

            for i in range(0, len(pts), step):

                x, y = pts[i][0], pts[i][1]

                cv2.putText(
                    mask,
                    text_value,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA
                )

        # ----------------------------------------------------
        # MARK START POINT
        # ----------------------------------------------------

        start_x, start_y = pts[0]

        cv2.circle(
            mask,
            (start_x, start_y),
            4,
            color,
            -1
        )

        # ----------------------------------------------------
        # MARK END POINT
        # ----------------------------------------------------

        end_x, end_y = pts[-1]

        cv2.circle(
            mask,
            (end_x, end_y),
            4,
            color,
            -1
        )

    # --------------------------------------------------------
    # SAVE OUTPUT IMAGE
    # --------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        f"output_{image_counter}_{image_name}"
    )

    cv2.imwrite(output_path, mask)

    print("Saved:", output_path)

print("\nAll utility line masks generated successfully.")