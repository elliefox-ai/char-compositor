# Character Compositor

A local web tool for extracting character figures from AI-generated image sheets and composing them into lineup images.

Built for AI art workflows where models like Stable Diffusion or Flux generate character sheets with multiple figures on a single image. The compositor lets you click individual figures, extract them with clean transparent backgrounds, and arrange them into a composite lineup image.

## Features

- **Three extraction modes:**
  - **Auto** — Full-image BiRefNet foreground extraction (best quality, GPU)
  - **Figure click** — YOLO detects individual persons, click to select one, BiRefNet extracts (great for multi-character sheets)
  - **SAM click/box** — Segment Anything Model with point or box prompts (manual control)
- **Image browser** — Scan directories, paginate through thousands of images
- **8 lineup slots** — Drag extracted figures into position
- **Live composite** — Adjustable spacing and background color, export as PNG
- **Multiple model backends** — Native BiRefNet (GPU, best quality) or ONNX rembg (CPU, faster)

## Setup

### 1. Install base requirements

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. (Optional) Install GPU backend for best quality

For native BiRefNet extraction (significantly better edge quality), you need a separate Python environment with PyTorch + CUDA:

```bash
# Create a GPU-capable environment
python -m venv ~/gpu-env
source ~/gpu-env/bin/activate
pip install torch torchvision transformers
pip install ultralytics  # for YOLO figure detection
```

### 3. Configure

All configuration is via environment variables:

```bash
# Directories to scan for images (comma-separated)
export COMPOSITOR_IMAGE_DIRS="/path/to/your/images"

# Directory picker entries (JSON array)
export COMPOSITOR_BASE_DIRS='[{"label":"My Output","path":"/path/to/your/images"}]'

# Path to GPU Python (optional — enables native BiRefNet)
export COMPOSITOR_BIREFNET_PYTHON="/path/to/gpu-env/bin/python"

# HuggingFace token (for BiRefNet model download)
export HF_TOKEN="hf_your_token_here"

# Port (default 8199)
export COMPOSITOR_PORT=8199
```

### 4. Run

```bash
python server.py
```

Open `http://localhost:8199` in your browser.

## How it works

| Mode | Detection | Extraction | Quality | Speed |
|------|-----------|------------|---------|-------|
| Auto | None (full image) | BiRefNet (GPU) | ★★★★★ | ~3-5s |
| Figure click | YOLO (person) | BiRefNet (GPU) | ★★★★★ | ~3-5s |
| SAM click | SAM (point/box) | rembg + SAM | ★★★☆☆ | ~2-3s |
| ONNX fallback | None | ISNet/BiRefNet ONNX | ★★★☆☆ | ~1-2s |

The **Figure click** mode is the recommended workflow for character sheets: YOLO finds person bounding boxes, you click the one you want, and BiRefNet extracts it with alpha-matting edge refinement.

## Requirements

- Python 3.10+
- Flask, Pillow, rembg, onnxruntime (base)
- PyTorch + CUDA GPU (optional, for native BiRefNet)
- Models auto-download on first run (~400MB SAM, ~900MB BiRefNet, ~12MB YOLO)

## License

MIT
