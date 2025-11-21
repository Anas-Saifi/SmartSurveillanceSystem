import os
import io
import time
import threading
from datetime import datetime
from collections import deque

import cv2
import numpy as np
from flask import Flask, render_template_string, Response, request, jsonify
from mtcnn import MTCNN
from keras_facenet import FaceNet
import requests

# ================== CONFIG ==================
TRAIN_DIR = "Training_images"
UNKNOWN_DIR = "Unknown_Faces"
LOG_DIR = "Logs"
ATTENDANCE_CSV = "Attendance.csv"

THRESHOLD = 1.0                     # FaceNet L2 distance (lower = stricter)
UNKNOWN_SAVE_INTERVAL = 10          # seconds between unknown snapshots/alerts
STREAM_FPS = 20                     # target mjpeg send rate

TELEGRAM_ENABLED = True             # default switch (can toggle in UI)
BOT_TOKEN = "8424094184:AAFz-rXOF-6sYn3drxVxIsWihkL3djCrig4"        # <-- set this
CHAT_ID = "6789940304"    # <-- set this (number, not username)
# ============================================

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(UNKNOWN_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
if not os.path.exists(ATTENDANCE_CSV):
    with open(ATTENDANCE_CSV, "w") as f:
        f.write("Name,Time\n")

# ------------- Model init -------------
detector = MTCNN()
embedder = FaceNet()

# ------------- Shared state -------------
known_names = []             # ["Anas", ...]
known_embs = []              # [np.array(512), ...]
last_unknown_time = 0.0
recent_unknowns = deque(maxlen=50)   # [(timestamp_str, path), ...]
alerts_enabled = TELEGRAM_ENABLED

# Latest frame (BGR) + overlay copy (for stream)
latest_frame_lock = threading.Lock()
latest_frame_bgr = None
latest_overlay_bgr = None
running = True

# ------------- Utilities -------------
def send_telegram(image_path, caption):
    if not alerts_enabled:
        return
    if not BOT_TOKEN or not CHAT_ID or "YOUR_" in BOT_TOKEN:
        return
    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        with open(image_path, "rb") as img:
            requests.post(url, data={"chat_id": CHAT_ID, "caption": caption}, files={"photo": img}, timeout=10)
    except Exception as e:
        print("Telegram error:", e)

def detect_largest_face(rgb_img):
    dets = detector.detect_faces(rgb_img)
    if not dets:
        return None
    # largest by area
    best = max(dets, key=lambda d: max(1, d['box'][2]) * max(1, d['box'][3]))
    x, y, w, h = best['box']
    H, W = rgb_img.shape[:2]
    x = max(0, x); y = max(0, y)
    w = max(1, min(w, W - x)); h = max(1, min(h, H - y))
    return (x, y, w, h)

def embed_from_box(rgb_img, box):
    if box is None: return None
    x, y, w, h = box
    face = rgb_img[y:y+h, x:x+w]
    if face.size == 0: return None
    face = cv2.resize(face, (160, 160))
    emb = embedder.embeddings([face])[0]
    return emb

def load_training():
    names, embs = [], []
    for fn in os.listdir(TRAIN_DIR):
        fp = os.path.join(TRAIN_DIR, fn)
        if not os.path.isfile(fp): continue
        if os.path.splitext(fn.lower())[1] not in [".jpg", ".jpeg", ".png"]: continue
        bgr = cv2.imread(fp)
        if bgr is None:
            print("WARNING: cannot read", fp)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box = detect_largest_face(rgb)
        emb = embed_from_box(rgb, box)
        if emb is None:
            print("WARNING: no face found in", fn)
            continue
        names.append(os.path.splitext(fn)[0])
        embs.append(emb)
    return names, embs

def mark_attendance(name):
    try:
        with open(ATTENDANCE_CSV, "r+") as f:
            seen = [line.split(",")[0] for line in f.readlines()]
            if name not in seen:
                f.write(f"{name},{datetime.now().strftime('%H:%M:%S')}\n")
    except:
        pass

def annotate_and_match(frame_bgr):
    """Return overlay_bgr, last_label (for UI) and maybe save unknown/alert."""
    global last_unknown_time
    overlay = frame_bgr.copy()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    dets = detector.detect_faces(rgb)

    last_label = None
    for det in dets:
        x, y, w, h = det['box']
        H, W = rgb.shape[:2]
        x = max(0, x); y = max(0, y)
        w = max(1, min(w, W - x)); h = max(1, min(h, H - y))

        emb = embed_from_box(rgb, (x, y, w, h))
        if emb is None: 
            continue

        if len(known_embs) == 0:
            label = "UNKNOWN"; color = (0, 0, 255); dist = 999.0
        else:
            dists = [np.linalg.norm(k - emb) if k is not None else 1e9 for k in known_embs]
            i = int(np.argmin(dists))
            dist = dists[i]
            if dist < THRESHOLD:
                label = known_names[i].upper()
                color = (0, 200, 0)
                mark_attendance(label)
            else:
                label = "UNKNOWN"; color = (0, 0, 255)

        last_label = label
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
        cv2.putText(overlay, f"{label} ({dist:.2f})", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Unknown handling (save + alert, with cooldown)
        if label == "UNKNOWN":
            now = time.time()
            if now - last_unknown_time > UNKNOWN_SAVE_INTERVAL:
                ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                outp = os.path.join(UNKNOWN_DIR, f"unknown_{ts}.jpg")
                cv2.imwrite(outp, frame_bgr)
                recent_unknowns.appendleft((ts, outp))
                with open(os.path.join(LOG_DIR, "unknown_log.txt"), "a") as log:
                    log.write(f"UNKNOWN {ts}\n")
                # Telegram
                send_telegram(outp, f"Unknown detected at {ts}")
                last_unknown_time = now

    # HUD
    cv2.putText(overlay, "Live: Q=Quit | Enroll in Dashboard | Reload in Dashboard",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)
    return overlay, last_label

# ------------- Background camera loop -------------
def camera_loop():
    global latest_frame_bgr, latest_overlay_bgr, running
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: cannot open camera")
        running = False
        return
    last_send = 0.0
    while running:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01); continue
        overlay, _ = annotate_and_match(frame)
        with latest_frame_lock:
            latest_frame_bgr = frame
            latest_overlay_bgr = overlay

        # pace loop to approx STREAM_FPS (reduce CPU)
        now = time.time()
        if now - last_send < 1.0 / max(1, STREAM_FPS):
            time.sleep(0.001)
        last_send = now
    cap.release()

# ------------- Enrollment helper -------------
def enroll_from_current(name):
    name = (name or "").strip()
    if not name:
        return False, "Empty name"
    if " " in name:
        name = name.replace(" ", "_")

    with latest_frame_lock:
        frame = None if latest_frame_bgr is None else latest_frame_bgr.copy()
    if frame is None:
        return False, "No camera frame available"

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    box = detect_largest_face(rgb)
    if box is None:
        return False, "No face visible"

    # unique filename
    base = os.path.join(TRAIN_DIR, name)
    out_path = base + ".jpg"
    i = 1
    while os.path.exists(out_path):
        out_path = f"{base}_{i}.jpg"; i += 1
    cv2.imwrite(out_path, frame)

    emb = embed_from_box(rgb, box)
    if emb is None:
        return False, "Could not compute embedding"

    known_names.append(os.path.splitext(os.path.basename(out_path))[0])
    known_embs.append(emb)
    return True, out_path

# ------------- Flask app -------------
app = Flask(__name__)

DASHBOARD_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Smart Surveillance Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; background:#0b0f14; color:#e6e6e6; }
    header { padding: 14px 20px; background:#101621; border-bottom:1px solid #1f2a3a; display:flex; align-items:center; justify-content:space-between; }
    .brand { font-weight:700; letter-spacing:.5px; }
    .wrap { display:grid; grid-template-columns: 2fr 1fr; gap:16px; padding:16px; }
    .card { background:#0f1520; border:1px solid #1f2a3a; border-radius:14px; padding:14px; }
    .title { font-weight:600; margin:0 0 10px; color:#dce3ee; }
    .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
    button, input[type=text] { background:#121a27; color:#e6e6e6; border:1px solid #263248; border-radius:10px; padding:8px 10px; }
    button { cursor:pointer; }
    button:hover { background:#172335; }
    .pill { font-size:12px; padding:6px 10px; border-radius:999px; background:#132033; border:1px solid #263248; }
    .live { width:100%; border-radius:10px; border:1px solid #28374f; }
    table { width:100%; border-collapse:collapse; }
    th, td { padding:8px; border-bottom:1px solid #1e2a3b; font-size:14px; }
    .ok { color:#6ee7b7; } .bad{ color:#f87171; }
  </style>
</head>
<body>
  <header>
    <div class="brand">Smart Surveillance</div>
    <div class="row">
      <span class="pill">Threshold: <span id="thresh">{{ threshold }}</span></span>
      <span class="pill">Alerts: <span id="alerts">{{ 'ON' if alerts else 'OFF' }}</span></span>
    </div>
  </header>

  <div class="wrap">
    <div class="card">
      <h3 class="title">Live Feed</h3>
      <img class="live" src="{{ url_for('video_feed') }}" />
      <div class="row" style="margin-top:10px">
        <form id="enrollForm" class="row" onsubmit="enroll(event)">
          <input type="text" id="name" placeholder="Name to enroll (no spaces)" required />
          <button>Enroll From Live Frame</button>
        </form>
        <button onclick="reloadRefs()">Reload References</button>
        <button onclick="toggleAlerts()">Toggle Alerts</button>
      </div>
      <div id="enrollMsg" style="margin-top:8px;"></div>
    </div>

    <div class="card">
      <h3 class="title">Status</h3>
      <div id="status"></div>
      <h3 class="title" style="margin-top:16px;">Recent Unknowns</h3>
      <table id="unknownsTbl">
        <thead><tr><th>Time</th><th>Snapshot</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

<script>
async function enroll(e){
  e.preventDefault();
  const name = document.getElementById('name').value.trim();
  if(!name){ return; }
  const r = await fetch('/enroll', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({name}) });
  const data = await r.json();
  const el = document.getElementById('enrollMsg');
  if(data.ok){ el.innerHTML = '<span class="ok">Enrolled: '+data.path+'</span>'; document.getElementById('name').value=''; }
  else { el.innerHTML = '<span class="bad">'+data.error+'</span>'; }
}

async function reloadRefs(){
  const r = await fetch('/reload', { method:'POST' });
  const data = await r.json();
  alert('Reloaded: '+data.count+' faces');
}

async function toggleAlerts(){
  const r = await fetch('/toggle_alerts', { method:'POST' });
  const data = await r.json();
  document.getElementById('alerts').innerText = data.enabled ? 'ON' : 'OFF';
}

async function refresh(){
  try {
    const s = await fetch('/api/status').then(r=>r.json());
    document.getElementById('thresh').innerText = s.threshold.toFixed(2);
    let html = '<div>Known faces: <b>'+s.known_count+'</b></div>';
    html += '<div>Alerts: <b>'+(s.alerts ? 'ON' : 'OFF')+'</b></div>';
    document.getElementById('status').innerHTML = html;

    const u = await fetch('/api/unknowns').then(r=>r.json());
    const tb = document.querySelector('#unknownsTbl tbody');
    tb.innerHTML = '';
    for(const row of u.rows){
      const tr = document.createElement('tr');
      tr.innerHTML = '<td>'+row.time+'</td><td><a href="'+row.path+'" target="_blank">Open</a></td>';
      tb.appendChild(tr);
    }
  } catch(e){}
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(DASHBOARD_HTML, threshold=THRESHOLD, alerts=alerts_enabled)

def mjpeg_generator():
    # Sends latest_overlay_bgr as multipart JPEG stream
    while running:
        with latest_frame_lock:
            frame = None if latest_overlay_bgr is None else latest_overlay_bgr.copy()
        if frame is None:
            time.sleep(0.01); continue
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            time.sleep(0.005); continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
        time.sleep(1.0 / STREAM_FPS)

@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/enroll", methods=["POST"])
def enroll():
    data = request.get_json(force=True, silent=True) or {}
    ok, msg = enroll_from_current(data.get("name"))
    return jsonify({"ok": ok, "path": msg if ok else None, "error": None if ok else msg})

@app.route("/reload", methods=["POST"])
def reload_refs():
    global known_names, known_embs
    names, embs = load_training()
    known_names = names
    known_embs = embs
    return jsonify({"ok": True, "count": len(known_names)})

@app.route("/toggle_alerts", methods=["POST"])
def toggle_alerts():
    global alerts_enabled
    alerts_enabled = not alerts_enabled
    return jsonify({"enabled": alerts_enabled})

@app.route("/api/status")
def api_status():
    return jsonify({
        "known_count": len(known_names),
        "threshold": THRESHOLD,
        "alerts": alerts_enabled
    })

@app.route("/api/unknowns")
def api_unknowns():
    # serve paths as relative routes (simple file serving by Flask's dev server)
    rows = [{"time": t, "path": f"/file?path={p}"} for (t, p) in list(recent_unknowns)]
    return jsonify({"rows": rows})

@app.route("/file")
def file_proxy():
    # extremely simple local file server for snapshots (read-only)
    path = request.args.get("path", "")
    path = os.path.abspath(path)
    # only allow inside project folder
    base = os.path.abspath(os.getcwd())
    if not path.startswith(base):
        return "Forbidden", 403
    if not os.path.exists(path):
        return "Not Found", 404
    # serve binary
    with open(path, "rb") as f:
        data = f.read()
    # naive type
    return Response(data, mimetype="image/jpeg")

def startup():
    global known_names, known_embs
    print("Loading references...")
    names, embs = load_training()
    known_names = names
    known_embs = embs
    print(f"Loaded {len(known_names)} reference faces")

    th = threading.Thread(target=camera_loop, daemon=True)
    th.start()

if __name__ == "__main__":
    startup()
    try:
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
    finally:
        running = False
