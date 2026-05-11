import cv2
import cvlib as cv
from cvlib.object_detection import draw_bbox
import matplotlib.pyplot as plt
from collections import Counter

# ---------------------------------------------------------------------------
# 1. Load image from local path
#    Replace this path with the actual image you want to analyse.
# ---------------------------------------------------------------------------
IMAGE_PATH = "sample.jpg"

image_bgr = cv2.imread(IMAGE_PATH)

if image_bgr is None:
    raise FileNotFoundError(
        f"Could not load image at '{IMAGE_PATH}'. "
        "Check the path and make sure the file exists."
    )

# OpenCV loads images in BGR; convert to RGB so colours are correct for both
# cvlib (which expects RGB) and Matplotlib (which also expects RGB).
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# ---------------------------------------------------------------------------
# 2. Run object detection
#    detect_common_objects uses a YOLOv4 model trained on the COCO dataset.
#    It returns:
#      bbox   – list of [x_min, y_min, x_max, y_max] bounding boxes
#      labels – list of class-name strings, one per bbox
#      conf   – list of confidence scores, one per bbox
#
#    enable_gpu=False  → use CPU inference (change to True if CUDA is available)
#    model="yolov4"    → use the full YOLOv4 weights (default)
# ---------------------------------------------------------------------------
bbox, labels, conf = cv.detect_common_objects(
    image_rgb,
    confidence=0.4,     # discard detections below 40 % confidence
    model="yolov4",
    enable_gpu=False,
)

# ---------------------------------------------------------------------------
# 3. Build a per-label count summary
# ---------------------------------------------------------------------------
label_counts = Counter(labels)

print("=== Detection Summary ===")
if label_counts:
    for obj, count in sorted(label_counts.items()):
        print(f"  {obj}: {count}")
else:
    print("  No objects detected.")
print(f"  Total detections: {len(labels)}")

# ---------------------------------------------------------------------------
# 4. Draw bounding boxes and labels on a copy of the image
# ---------------------------------------------------------------------------
annotated = draw_bbox(image_rgb.copy(), bbox, labels, conf, write_conf=True)

# ---------------------------------------------------------------------------
# 5. Build a count overlay string to display in the plot title / annotation
# ---------------------------------------------------------------------------
summary_lines = [f"{obj}: {count}" for obj, count in sorted(label_counts.items())]
summary_text  = "  |  ".join(summary_lines) if summary_lines else "No objects detected"

# ---------------------------------------------------------------------------
# 6. Display results with Matplotlib
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Original image (left panel)
axes[0].imshow(image_rgb)
axes[0].set_title("Original Image", fontsize=14, fontweight="bold")
axes[0].axis("off")

# Annotated image with bounding boxes (right panel)
axes[1].imshow(annotated)
axes[1].set_title(
    f"Detected Objects\n{summary_text}",
    fontsize=13,
    fontweight="bold",
    color="darkblue",
)
axes[1].axis("off")

plt.suptitle(
    f"Object Detection  —  {len(labels)} object(s) found",
    fontsize=15,
    fontweight="bold",
    y=1.01,
)
plt.tight_layout()
plt.show()
