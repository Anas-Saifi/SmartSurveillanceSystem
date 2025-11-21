import cv2
import face_recognition
import numpy as np

img = cv2.imread("Training_images/Anas.jpg")
print("Image loaded:", img is not None)

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
rgb = np.ascontiguousarray(rgb)  # << THIS IS THE FIX

faces = face_recognition.face_locations(rgb)
print("Detected faces:", faces)
