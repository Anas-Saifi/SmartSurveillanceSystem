from PIL import Image
import cv2

# Load original
img = Image.open("Training_images/Anas.jpeg")

# Convert to RGB (forces correct format)
img = img.convert("RGB")

# Save as proper clean JPEG
img.save("Training_images/Anas_clean.jpg")

print("Saved cleaned image: Anas_clean.jpg")
