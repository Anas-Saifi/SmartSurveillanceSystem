import cv2
import numpy as np

img = cv2.imread("Training_images/Anas.jpg", cv2.IMREAD_UNCHANGED)
print("Original dtype:", img.dtype)

# Convert to 8-bit if necessary
if img.dtype != np.uint8:
    img = (img / 256).astype(np.uint8)

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (800, 800))  # normalize size
img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

cv2.imwrite("Training_images/Anas_FIXED.jpg", img)
print("Saved Training_images/Anas_FIXED.jpg ✅")
