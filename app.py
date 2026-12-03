from pathlib import Path
import io, csv, json, random, time
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from PIL import Image, ImageDraw, ImageFilter, ImageStat
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
app = Flask(__name__)
app.secret_key = "defectlab-local-demo-change-this"
CLASSES = ["scratch", "dent", "crack", "spot"]

def make_sample(kind="scratch", severity=55, seed=42, material="Brushed metal", size=(640, 360)):
    rng = random.Random(int(seed))
    w, h = size
    colors = {
        "Brushed metal": (135, 151, 163),
        "Plastic housing": (92, 111, 132),
        "Ceramic tile": (204, 211, 220),
        "Painted panel": (55, 69, 88),
    }
    base = Image.new("RGB", size, colors.get(material, (135, 151, 163)))
    px = np.asarray(base).astype(np.int16)
    noise = np.random.default_rng(int(seed)).normal(0, 7, (h, w, 1))
    px = np.clip(px + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(px, "RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for x in range(0, w, 24):
        draw.line((x, 0, x, h), fill=(255,255,255,22), width=1)
    count = max(1, round(int(severity) / 20))
    for _ in range(count):
        x, y = rng.randint(45, w-45), rng.randint(35, h-35)
        angle = rng.uniform(-0.8, 0.8)
        length = rng.randint(25, 60) * (0.5 + severity/100)
        dx, dy = int(np.cos(angle)*length), int(np.sin(angle)*length)
        if kind in ("scratch", "crack"):
            color = (15, 23, 42, 230) if kind == "crack" else (235, 242, 250, 230)
            draw.line((x-dx//2, y-dy//2, x+dx//2, y+dy//2), fill=color, width=max(1, int(severity/35)))
            if kind == "crack":
                for j in range(3):
                    bx = x + rng.randint(-15, 15); by = y + rng.randint(-12, 12)
                    draw.line((x, y, bx, by), fill=(20,25,35,200), width=1)
        elif kind == "dent":
            r = int(7 + severity/7)
            draw.ellipse((x-r, y-r//2, x+r, y+r//2), fill=(20,30,45,100), outline=(245,248,252,180), width=2)
            draw.arc((x-r, y-r//2, x+r, y+r//2), 190, 350, fill=(255,255,255,190), width=2)
        else:
            r = int(4 + severity/12)
            draw.ellipse((x-r, y-r, x+r, y+r), fill=(35,43,55,210), outline=(235,240,245,110))
    draw.rounded_rectangle((12, 12, 250, 40), radius=7, fill=(15,23,42,205))
    draw.text((22, 22), "SIMULATED SAMPLE • NOT A TRAINED GAN", fill=(255,255,255,255))
    return img

def image_metrics(img):
    rgb = img.convert("RGB").resize((256, 256))
    arr = np.asarray(rgb).astype(np.float32)
    gray = arr.mean(axis=2)
    return {
        "width": img.width, "height": img.height,
        "mean_brightness": round(float(gray.mean()), 2),
        "contrast_std": round(float(gray.std()), 2),
        "edge_energy": round(float(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()), 2),
    }

def save_log(record):
    path = OUT / "inspection_log.csv"
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp","filename","result","note","width","height","mean_brightness","contrast_std","edge_energy"])
        if not exists: writer.writeheader()
        writer.writerow(record)

@app.route("/", methods=["GET"])
def index():
    log_path = OUT / "inspection_log.csv"
    records = []
    if log_path.exists():
        with log_path.open(newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))[-8:][::-1]
    return render_template("index.html", records=records, total=len(records))

@app.route("/generate", methods=["POST"])
def generate():
    kind = request.form.get("kind", "scratch")
    if kind not in CLASSES: kind = "scratch"
    try:
        severity = max(15, min(95, int(request.form.get("severity", 55))))
        seed = max(1, min(999999, int(request.form.get("seed", 42))))
    except ValueError:
        severity, seed = 55, 42
    material = request.form.get("material", "Brushed metal")
    if material not in ["Brushed metal", "Plastic housing", "Ceramic tile", "Painted panel"]:
        material = "Brushed metal"
    img = make_sample(kind, severity, seed, material)
    name = f"sample_{kind}_{seed}_{int(time.time())}.png"
    img.save(OUT / name)
    flash(f"Created illustrative {kind} sample. This is procedural simulation, not GAN output.", "info")
    return redirect(url_for("index", sample=name, kind=kind, severity=severity, seed=seed))

@app.route("/sample/<path:name>")
def sample_file(name):
    path = (OUT / name).resolve()
    if OUT.resolve() not in path.parents or not path.exists():
        return "Sample not found", 404
    return send_file(path, mimetype="image/png")

@app.route("/inspect", methods=["POST"])
def inspect():
    file = request.files.get("image")
    if not file or not file.filename:
        flash("Choose an image before running inspection.", "error")
        return redirect(url_for("index"))
    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        flash("That file could not be read as an image.", "error")
        return redirect(url_for("index"))
    metrics = image_metrics(img)
    filename = Path(file.filename).name[:120]
    # Honest baseline: no classifier prediction is made unless a separately trained model is integrated.
    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename, "result": "Needs review",
        "note": "Image statistics only; no AI classification",
        **metrics
    }
    save_log(record)
    flash(f"Image analyzed. Brightness {metrics['mean_brightness']}, contrast {metrics['contrast_std']}; these are image statistics, not defect predictions.", "info")
    return redirect(url_for("index"))

@app.route("/download-log")
def download_log():
    path = OUT / "inspection_log.csv"
    if not path.exists():
        path.write_text("timestamp,filename,result,note,width,height,mean_brightness,contrast_std,edge_energy\n", encoding="utf-8")
    return send_file(path, as_attachment=True, download_name="defectlab_inspection_log.csv", mimetype="text/csv")

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
