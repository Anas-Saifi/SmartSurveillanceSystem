# Smart Surveillance + Live Enrollment (MTCNN + FaceNet)
# Keys:
#   Q  -> quit
#   E  -> enroll current face (type name in console)
#   R  -> reload all training images from disk

import os
import time
import cv2
import numpy as np
from mtcnn import MTCNN
from keras_facenet import FaceNet
from datetime import datetime

import requests

BOT_TOKEN = "8424094184:AAFz-rXOF-6sYn3drxVxIsWihkL3djCrig4"
CHAT_ID = "6789940304"

def send_telegram_alert(image_path):
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        with open(image_path, "rb") as img:
            requests.post(
                url,
                data={"chat_id": CHAT_ID, "caption": "⚠️ Unknown person detected"},
                files={"photo": img}
            )
        print("[+] Telegram alert sent.")
    except Exception as e:
        print("[-] Telegram error:", e)

# ============== Config ==============
TRAIN_DIR = "Training_images"
ATTENDANCE_CSV = "Attendance.csv"         # kept if you still want attendance logs
UNKNOWN_DIR = "Unknown_Faces"
LOG_DIR = "Logs"
THRESHOLD = 1.0                            # FaceNet L2 distance (strict)
UNKNOWN_SAVE_INTERVAL = 10                 # seconds
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
if not os.path.exists(ATTENDANCE_CSV):
    with open(ATTENDANCE_CSV, "w") as f:
        f.write("Name,Time\n")
# ====================================

detector = MTCNN()
embedder = FaceNet()

def detect_largest_face(rgb_img):
    """Return (x,y,w,h) for the largest detected face, or None."""
    dets = detector.detect_faces(rgb_img)
    if not dets:
        return None
    # pick the largest face by area
    best = max(dets, key=lambda d: d['box'][2] * d['box'][3])
    x,y,w,h = best['box']
    # clamp to image bounds
    h_img, w_img = rgb_img.shape[:2]
    x = max(0, x); y = max(0, y)
    w = max(1, min(w, w_img - x)); h = max(1, min(h, h_img - y))
    return (x,y,w,h)

def face_embedding_from_crop(rgb_img, box):
    x,y,w,h = box
    face = rgb_img[y:y+h, x:x+w]
    if face.size == 0:
        return None
    face = cv2.resize(face, (160,160))
    emb = embedder.embeddings([face])[0]
    return emb

def load_training_images():
    imgs, names = [], []
    for fn in os.listdir(TRAIN_DIR):
        fp = os.path.join(TRAIN_DIR, fn)
        if not os.path.isfile(fp):
            continue
        if os.path.splitext(fn.lower())[1] not in [".jpg",".jpeg",".png"]:
            continue
        img_bgr = cv2.imread(fp)
        if img_bgr is None:
            print(f"WARNING: could not read {fp}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        imgs.append(img_rgb)
        names.append(os.path.splitext(fn)[0])
    return imgs, names

def encode_faces(img_list):
    embs = []
    for i, img in enumerate(img_list):
        box = detect_largest_face(img)
        if box is None:
            print("WARNING: no face in training image index", i)
            embs.append(None)
            continue
        emb = face_embedding_from_crop(img, box)
        embs.append(emb)
    return embs

def mark_attendance(name):
    with open(ATTENDANCE_CSV, "r+") as f:
        seen = [line.split(",")[0] for line in f.readlines()]
        if name not in seen:
            f.write(f"{name},{datetime.now().strftime('%H:%M:%S')}\n")

def enroll_current_frame(frame_bgr, prompt_text="Enter name to enroll (no spaces): "):
    """
    - Prompts for a name in console.
    - Detects largest face in current frame.
    - Saves image to TRAIN_DIR/<name>.jpg (auto-increments if exists).
    - Returns (saved_name, embedding) or (None, None) on failure.
    """
    name = input(prompt_text).strip()
    if not name:
        print("Enrollment aborted: empty name.")
        return None, None
    if " " in name:
        name = name.replace(" ", "_")

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    box = detect_largest_face(rgb)
    if box is None:
        print("Enrollment failed: no face visible.")
        return None, None

    # ensure unique filename if exists
    base = os.path.join(TRAIN_DIR, f"{name}")
    out_path = base + ".jpg"
    idx = 1
    while os.path.exists(out_path):
        out_path = f"{base}_{idx}.jpg"
        idx += 1

    # save the full frame (gives more context)
    cv2.imwrite(out_path, frame_bgr)
    print(f"Saved enrollment image: {out_path}")

    emb = face_embedding_from_crop(rgb, box)
    if emb is None:
        print("Enrollment failed: embedding error.")
        return None, None

    # return the actual enrolled label (filename without extension)
    enrolled_label = os.path.splitext(os.path.basename(out_path))[0]
    return enrolled_label, emb

# Load + encode existing references
train_imgs, names = load_training_images()
known_embeddings = encode_faces(train_imgs)
print("Encoding Complete")
last_unknown_time = 0

cap = cv2.VideoCapture(0)
print("Press E to enroll current face; R to reload; Q to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detections = detector.detect_faces(rgb)

    for det in detections:
        x,y,w,h = det['box']
        # clamp to image bounds
        H,W = rgb.shape[:2]
        x = max(0, x); y = max(0, y)
        w = max(1, min(w, W - x)); h = max(1, min(h, H - y))

        emb = face_embedding_from_crop(rgb, (x,y,w,h))
        if emb is None:
            continue

        # distances to known
        dists = []
        for ref in known_embeddings:
            if ref is None:
                dists.append(1e9)
            else:
                dists.append(np.linalg.norm(ref - emb))
                if len(dists) == 0:
                    label, color, min_dist = "UNKNOWN", (0,0,255), 999.0
        else:
            mi = int(np.argmin(dists))
            min_dist = dists[mi]
            if min_dist < THRESHOLD and names[mi]:
                label, color = names[mi].upper(), (0,255,0)
                mark_attendance(label)
            else:
                label, color = "UNKNOWN", (0,0,255)

        # --- UNKOWN HANDLING (FIXED LOCATION) ---
        if label == "UNKNOWN":
            now_t = time.time()
            if now_t - last_unknown_time > UNKNOWN_SAVE_INTERVAL:
                ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                outp = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
                cv2.imwrite(outp, frame)
                with open(os.path.join(LOG_DIR, "unknown_log.txt"), "a") as log:
                    log.write(f"UNKNOWN {ts}\n")
                print(f"[ALERT] Unknown captured {ts}")

                send_telegram_alert(outp)

                last_unknown_time = now_t



        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, f"{label} ({min_dist:.2f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # HUD
    cv2.putText(frame, "E: Enroll  R: Reload  Q: Quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

    cv2.imshow("Smart Surveillance + Enrollment", frame)
    k = cv2.waitKey(1) & 0xFF

    if k in [ord('q'), ord('Q')]:
        break

    if k in [ord('r'), ord('R')]:
        print("Reloading training images from disk...")
        train_imgs, names = load_training_images()
        known_embeddings = encode_faces(train_imgs)
        print("Reload complete.")

    if k in [ord('e'), ord('E')]:
        print("\n--- Enrollment Mode ---")
        print("Look straight at the camera, then type the name in this console.")
        # freeze the current frame to avoid mismatch
        saved_name, new_emb = enroll_current_frame(frame, "Enter name to enroll (no spaces): ")
        if saved_name and new_emb is not None:
            names.append(saved_name)
            known_embeddings.append(new_emb)
            print(f"Enrolled: {saved_name}")
        else:
            print("Enrollment canceled or failed.")
        print("--- Exit Enrollment ---\n")

cap.release()
cv2.destroyAllWindows()
