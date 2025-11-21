import cv2

name = "Anas"  # change this if needed

cap = cv2.VideoCapture(0)
while True:
    success, img = cap.read()
    cv2.imshow("Press S to capture", img)

    if cv2.waitKey(1) & 0xFF == ord('s'):
        cv2.imwrite(f"Training_images/{name}.jpg", img)
        print(f"Saved Training_images/{name}.jpg")
        break

cap.release()
cv2.destroyAllWindows()
