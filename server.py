#!/usr/bin/env python3
"""
Character Compositor Server

A local web tool for extracting character figures from image sheets and
composing them into lineup images. Designed for AI-generated character sheets.

Three extraction modes:
  - Auto: Full BiRefNet foreground extraction (best quality)
  - Figure click: YOLO person detection + BiRefNet (click a specific figure)
  - SAM click/box: Segment Anything Model with point or box prompts

Requirements:
  - Flask, Pillow, rembg, onnxruntime (CPU or GPU)
  - For native BiRefNet: torch, torchvision, transformers (GPU recommended)
  - For figure detection: ultralytics (YOLO)

See README.md for setup instructions.
"""

import io
import os
import json
import base64
import subprocess
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from PIL import Image
from rembg import remove, new_session

app = Flask(__name__, static_folder='.')

# --- Configuration (override via environment variables) ---

# Directories to scan for images (comma-separated env var or default)
IMAGE_DIRS = os.environ.get(
    "COMPOSITOR_IMAGE_DIRS",
    "/mnt/e/comfyui/output,/mnt/shared/comfy-output",
).split(",")

# Base directories for the directory picker (JSON env var or default)
BASE_DIRS = json.loads(os.environ.get(
    "COMPOSITOR_BASE_DIRS",
    json.dumps([
        {"label": "Output", "path": "/mnt/e/comfyui/output"},
        {"label": "Shared", "path": "/mnt/shared/comfy-output"},
    ]),
))

# Python env with torch+CUDA for native BiRefNet (optional — falls back to ONNX)
BIREFNET_PYTHON = os.environ.get("COMPOSITOR_BIREFNET_PYTHON", "")

# HuggingFace token (for BiRefNet model download)
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# Port to serve on
PORT = int(os.environ.get("COMPOSITOR_PORT", "8199"))

# --- Sensitive env for subprocess ---
def _subprocess_env():
    env = dict(os.environ)
    if HF_TOKEN:
        env["HF_TOKEN"] = HF_TOKEN
    return env

# --- Model loading ---

# Load SAM only (for click/box modes). Auto mode uses native BiRefNet via subprocess.
print("Loading SAM model (for click/box modes)...")
sam_session = new_session("sam")
print("SAM ready. Auto mode uses native BiRefNet via subprocess.")
print("ONNX models (isnet/birefnet/anime) load on demand.")

# Lazy-loaded ONNX sessions
auto_session = None
isnet_session = None
anime_session = None

def _get_onnx_session(model):
    global auto_session, isnet_session, anime_session
    if model == 'birefnet' and auto_session is None:
        auto_session = new_session("birefnet-general")
    elif model == 'isnet' and isnet_session is None:
        isnet_session = new_session("isnet-general-use")
    elif model == 'anime' and anime_session is None:
        anime_session = new_session("isnet-anime")
    return {'birefnet': auto_session, 'isnet': isnet_session, 'anime': anime_session}.get(model)

# --- Image scanning ---

_custom_dir = None

def scan_images():
    """Fast directory scan using os.scandir (single level, no recursion)."""
    dirs = [_custom_dir] if _custom_dir else IMAGE_DIRS
    images = []
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            for entry in os.scandir(d):
                if entry.is_file() and entry.name.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    images.append((entry.stat().st_mtime, entry.path))
        except PermissionError:
            pass
    images.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in images]


# --- Routes ---

@app.route('/')
def index():
    return send_file('index.html')


@app.route('/api/images')
def list_images():
    """Paginated image list. ?page=1&limit=50."""
    page = int(request.args.get('page', 1))
    limit = int(request.args.get('limit', 50))
    all_images = scan_images()
    total = len(all_images)
    start = (page - 1) * limit
    end = start + limit
    page_images = all_images[start:end]
    return jsonify({
        "images": [{"path": p, "name": os.path.basename(p)} for p in page_images],
        "total": total,
        "page": page,
        "limit": limit,
        "hasMore": end < total,
    })


@app.route('/api/set-dir', methods=['POST'])
def set_dir():
    global _custom_dir
    data = request.json
    path = data.get('path', '').strip()
    if path and os.path.isdir(path):
        _custom_dir = path
        return jsonify({"ok": True, "dir": path})
    return jsonify({"error": "Directory not found"}), 404


@app.route('/api/dirs')
def list_dirs():
    """Return top-level dirs + all subfolders one level deep."""
    dirs = []
    seen = set()
    for base in BASE_DIRS:
        bp = base["path"]
        if not os.path.isdir(bp):
            continue
        dirs.append(base)
        seen.add(bp)
        try:
            for d in sorted(os.listdir(bp)):
                full = os.path.join(bp, d)
                if not os.path.isdir(full) or full in seen:
                    continue
                dirs.append({"label": f"{base['label']}/{d}", "path": full})
                seen.add(full)
        except PermissionError:
            pass
    return jsonify(dirs)


@app.route('/api/image')
def get_image():
    path = request.args.get('path', '')
    if not path or not os.path.isfile(path):
        return jsonify({"error": "File not found"}), 404
    return send_file(path)


@app.route('/api/thumb')
def get_thumb():
    """Fast thumbnail — max 400px, WebP."""
    path = request.args.get('path', '')
    if not path or not os.path.isfile(path):
        return jsonify({"error": "File not found"}), 404
    try:
        img = Image.open(path)
        img.thumbnail((400, 400), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format='WEBP', quality=80)
        buf.seek(0)
        return send_file(buf, mimetype='image/webp')
    except Exception:
        return send_file(path)


# --- Extraction helpers ---

def _encode_cutout(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


# Path to native BiRefNet extraction scripts (same directory as server.py)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BIREFNET_SCRIPT = os.path.join(SCRIPT_DIR, "birefnet_extract.py")
FIGURE_SCRIPT = os.path.join(SCRIPT_DIR, "figure_extract.py")


@app.route('/api/extract-auto', methods=['POST'])
def extract_auto():
    """Auto-extract foreground figure.
    model='native' uses full BiRefNet on GPU (best quality, ~3-5s).
    model='birefnet'/'isnet'/'anime' use ONNX rembg (faster, lower quality).
    """
    data = request.json
    image_path = data.get('image', '')
    model = data.get('model', 'native')

    if not image_path or not os.path.isfile(image_path):
        return jsonify({"error": "File not found"}), 404

    # Native BiRefNet path (best quality)
    if model == 'native' and BIREFNET_PYTHON:
        try:
            with open(image_path, 'rb') as f:
                input_data = f.read()
            result = subprocess.run(
                [BIREFNET_PYTHON, BIREFNET_SCRIPT],
                input=input_data,
                capture_output=True,
                timeout=30,
                env=_subprocess_env(),
            )
            if result.returncode != 0:
                return jsonify({"error": "BiRefNet failed: " + result.stderr.decode()[:200]}), 500

            cutout_img = Image.open(io.BytesIO(result.stdout)).convert('RGBA')
            return jsonify({
                "cutout": _encode_cutout(cutout_img),
                "width": cutout_img.width,
                "height": cutout_img.height,
                "model": "native-birefnet",
            })
        except subprocess.TimeoutExpired:
            return jsonify({"error": "BiRefNet timed out (>30s)"}), 504
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    # ONNX rembg fallback
    if model == 'native':
        model = 'birefnet'  # fallback if no BiRefNet python configured

    sess = _get_onnx_session(model) or _get_onnx_session('birefnet')

    with open(image_path, 'rb') as f:
        input_data = f.read()

    try:
        mask_bytes = remove(input_data, session=sess, only_mask=True)
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert('L')

        cutout_bytes = remove(input_data, session=sess, only_mask=False)
        cutout_img = Image.open(io.BytesIO(cutout_bytes)).convert('RGBA')

        bbox = mask_img.getbbox()
        if not bbox:
            return jsonify({"error": "No subject detected"}), 400

        cutout_cropped = cutout_img.crop(bbox)

        return jsonify({
            "cutout": _encode_cutout(cutout_cropped),
            "bbox": bbox,
            "width": cutout_cropped.width,
            "height": cutout_cropped.height,
            "model": model,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/extract-sam', methods=['POST'])
def extract_sam():
    """SAM-based extraction with point or box prompt.

    Supports:
      - Point: {"x": 724, "y": 740} → segments region around point
      - Box: {"box": [x1, y1, x2, y2]} → segments within bounding box
    """
    data = request.json
    image_path = data.get('image', '')
    box = data.get('box', None)
    point = data.get('point', None)

    if not image_path or not os.path.isfile(image_path):
        return jsonify({"error": "File not found"}), 404

    sam_prompt = []
    if box:
        sam_prompt.append({"type": "rectangle", "data": [int(box[0]), int(box[1]), int(box[2]), int(box[3])], "label": 0})
    if point:
        sam_prompt.append({"type": "point", "data": [int(point[0]), int(point[1])], "label": 1})

    if not sam_prompt:
        return jsonify({"error": "Need either point or box prompt"}), 400

    with open(image_path, 'rb') as f:
        input_data = f.read()

    try:
        mask_bytes = remove(
            input_data, session=sam_session, only_mask=True,
            sam_prompt=sam_prompt,
        )
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert('L')

        cutout_bytes = remove(
            input_data, session=sam_session, only_mask=False,
            sam_prompt=sam_prompt,
        )
        cutout_img = Image.open(io.BytesIO(cutout_bytes)).convert('RGBA')

        bbox = mask_img.getbbox()
        if bbox:
            cutout_img = cutout_img.crop(bbox)

        return jsonify({
            "cutout": _encode_cutout(cutout_img),
            "bbox": bbox,
            "width": cutout_img.width,
            "height": cutout_img.height,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# --- YOLO + BiRefNet figure extraction ---

@app.route('/api/detect-figures', methods=['POST'])
def detect_figures():
    """Detect person bounding boxes in an image using YOLO."""
    data = request.json
    image_path = data.get('image', '')
    if not image_path or not os.path.isfile(image_path):
        return jsonify({"error": "File not found"}), 404
    if not BIREFNET_PYTHON:
        return jsonify({"error": "Figure detection requires COMPOSITOR_BIREFNET_PYTHON"}), 501
    try:
        result = subprocess.run(
            [BIREFNET_PYTHON, FIGURE_SCRIPT, "detect", image_path],
            capture_output=True, timeout=15, env=_subprocess_env(),
        )
        if result.returncode != 0:
            return jsonify({"error": result.stderr.decode()[:200]}), 500
        boxes = json.loads(result.stdout.decode())
        return jsonify(boxes)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Detection timed out"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/extract-figure', methods=['POST'])
def extract_figure():
    """Click-to-extract: YOLO finds the person box, BiRefNet extracts."""
    data = request.json
    image_path = data.get('image', '')
    click_x = data.get('x', 0)
    click_y = data.get('y', 0)
    if not image_path or not os.path.isfile(image_path):
        return jsonify({"error": "File not found"}), 404
    if not BIREFNET_PYTHON:
        return jsonify({"error": "Figure extraction requires COMPOSITOR_BIREFNET_PYTHON"}), 501
    try:
        result = subprocess.run(
            [BIREFNET_PYTHON, FIGURE_SCRIPT, "extract", image_path, str(click_x), str(click_y)],
            capture_output=True, timeout=30, env=_subprocess_env(),
        )
        if result.returncode != 0:
            err = result.stderr.decode().strip()[:200]
            return jsonify({"error": err}), 500
        cutout_img = Image.open(io.BytesIO(result.stdout)).convert('RGBA')
        return jsonify({
            "cutout": _encode_cutout(cutout_img),
            "width": cutout_img.width,
            "height": cutout_img.height,
            "model": "yolo+birefnet",
        })
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Extraction timed out (>30s)"}), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=False)
