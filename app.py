# app.py
import os, io, csv, base64, threading, datetime as dt, pathlib
import numpy as np
from PIL import Image, ImageOps
from flask import Flask, render_template, request
from asgiref.wsgi import WsgiToAsgi

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
BASE_DIR = pathlib.Path(__file__).resolve().parent

MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "mnt" / "data" / "fashion_mnist_cnn.h5"))
TEMPLATE_DIR = str(BASE_DIR / "views")
STATIC_DIR = str(BASE_DIR / "static")  # optional
LOG_CSV = str(BASE_DIR / "mnt" / "data" / "eval_log.csv")
MAX_MB = 8

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024


import tensorflow as tf

def _resolve_model_path(p: str) -> str:
    pth = pathlib.Path(p)
    if pth.is_file():
        return str(pth)
    if not pth.is_absolute():
        alt = pathlib.Path("/") / p
        if alt.is_file():
            return str(alt)
    return str(p)  # biar errornya jelas kalau tetap tak ada

MODEL_PATH = _resolve_model_path(MODEL_PATH)

if not pathlib.Path(MODEL_PATH).is_file():
    raise FileNotFoundError(f"Model tidak ditemukan di: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
_model_lock = threading.Lock()

CLASS_NAMES = [
    "T-shirt/top","Trouser","Pullover","Dress","Coat",
    "Sandal","Shirt","Sneaker","Bag","Ankle boot"
]

def preprocess_to_fashion_mnist(file_like, invert=False):
    img = Image.open(file_like).convert("L")
    img = ImageOps.pad(img, (28, 28), method=Image.Resampling.LANCZOS, color=0)
    arr = np.array(img).astype("float32") / 255.0
    if invert:
        arr = 1.0 - arr
    arr = arr.reshape(1, 28, 28, 1)
    return img, arr

def pil_to_base64(pil_img, fmt="PNG", scale=140):
    big = pil_img.resize((scale, scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    big.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def log_eval(filename, invert, probs):
    os.makedirs(pathlib.Path(LOG_CSV).parent, exist_ok=True)
    header = ["timestamp","filename","invert","top1_label","top1_prob"] + [f"class_{i}" for i in range(10)]
    row = [dt.datetime.utcnow().isoformat()+"Z", filename, invert]
    top_i = int(np.argmax(probs))
    row += [CLASS_NAMES[top_i], float(probs[top_i])]
    row += [float(p) for p in probs]
    write_header = not os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header: w.writerow(header)
        w.writerow(row)

@app.get("/healthz")
def healthz():
    return {"status": "ok", "tf": tf.__version__, "model": pathlib.Path(MODEL_PATH).name}

@app.get("/")
def home():
    return render_template("index.html")

@app.post("/predict")
def predict_form():
    f = request.files.get("file")
    if not f or f.filename == "":
        return render_template("index.html", error="Silakan upload gambar (JPG/PNG) terlebih dahulu.")
    invert = request.form.get("invert") == "on"

    try:
        pil28, xin = preprocess_to_fashion_mnist(f.stream, invert=invert)
    except Exception:
        return render_template("index.html", error="File tidak bisa dibaca sebagai gambar."), 400

    with _model_lock:
        probs = model.predict(xin, verbose=0)[0]
    probs = probs.astype(float)

    # Top-3 (ranking)
    ranked = [
        {"label": CLASS_NAMES[i], "prob": float(probs[i])}
        for i in range(len(CLASS_NAMES))
    ]
    ranked.sort(key=lambda x: x["prob"], reverse=True)
    top3 = ranked[:3]

    prob_rows = ranked

    # log
    log_eval(f.filename, invert, probs)

    img_b64 = pil_to_base64(pil28, scale=140)

    return render_template(
        "result.html",
        image_data=img_b64,
        invert=invert,
        best_label=top3[0]["label"],
        best_score=top3[0]["prob"],
        top3=top3,
        prob_rows=prob_rows,
    )

asgi_app = WsgiToAsgi(app)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
