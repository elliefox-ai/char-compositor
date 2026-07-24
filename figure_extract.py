#!/usr/bin/env python3
"""YOLO person detection + BiRefNet extraction.

Input:  image path + click coordinates (argv)
Output: JSON with detected figures (bounding boxes) OR RGBA PNG (extraction mode)

Requires: torch, torchvision, transformers, ultralytics, numpy, Pillow
Models: yolo11n.pt (auto-downloads), ZhengPeng7/BiRefNet_dynamic

Set HF_TOKEN environment variable if you need HuggingFace authentication.
"""

import sys
import os
import io
import json
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import transformers

# --- YOLO person detection ---

_yolo = None

def get_yolo():
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO
        _yolo = YOLO("yolo11n.pt")
    return _yolo

def detect_persons(image_pil):
    """Returns list of [x1, y1, x2, y2] bounding boxes for detected persons."""
    model = get_yolo()
    img_array = np.array(image_pil.convert("RGB"))
    results = model(img_array, classes=[0], verbose=False)  # class 0 = person
    boxes = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append([int(x1), int(y1), int(x2), int(y2)])
    return boxes

# --- BiRefNet extraction ---

def mean_blur(x, kernel_size):
    if kernel_size % 2 == 0:
        pad_l = kernel_size // 2 - 1
        pad_r = kernel_size // 2
        pad_t = kernel_size // 2 - 1
        pad_b = kernel_size // 2
    else:
        pad_l = pad_r = pad_t = pad_b = kernel_size // 2
    x_padded = torch.nn.functional.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='replicate')
    return torch.nn.functional.avg_pool2d(
        x_padded, kernel_size=(kernel_size, kernel_size), stride=1, count_include_pad=False
    )

def fb_blur_fusion_gpu(image, FG, B, alpha, r=90):
    to_f32 = lambda x: x.to(torch.float32) if x.dtype != torch.float32 else x
    image, FG, B, alpha = to_f32(image), to_f32(FG), to_f32(B), to_f32(alpha)
    blurred_alpha = mean_blur(alpha, kernel_size=r)
    blurred_FGA = mean_blur(FG * alpha, kernel_size=r)
    blurred_FG = blurred_FGA / (blurred_alpha + 1e-5)
    blurred_B1A = mean_blur(B * (1 - alpha), kernel_size=r)
    blurred_B = blurred_B1A / ((1 - blurred_alpha) + 1e-5)
    FG_out = blurred_FG + alpha * (image - alpha * blurred_FG - (1 - alpha) * blurred_B)
    return torch.clamp(FG_out, 0, 1), blurred_B

def refine_foreground(image_pil, mask_pil, r=90):
    if mask_pil.size != image_pil.size:
        mask_pil = mask_pil.resize(image_pil.size)
    image = transforms.functional.to_tensor(image_pil).float().cuda().unsqueeze(0)
    mask = transforms.functional.to_tensor(mask_pil).float().cuda().unsqueeze(0)
    FG, blur_B = fb_blur_fusion_gpu(image, image, image, mask, r=r)
    FG = fb_blur_fusion_gpu(image, FG, blur_B, mask, r=6)[0]
    FG = FG.squeeze().mul(255).to(torch.uint8)
    FG = FG.permute(1, 2, 0).contiguous().cpu().numpy()
    return Image.fromarray(np.ascontiguousarray(FG))

_birefnet = None

def get_birefnet():
    global _birefnet
    if _birefnet is None:
        model_name = "ZhengPeng7/BiRefNet_dynamic"
        print(f"Loading {model_name}...", file=sys.stderr)
        _birefnet = transformers.AutoModelForImageSegmentation.from_pretrained(
            model_name, trust_remote_code=True,
            token=os.environ.get("HF_TOKEN"),
        )
        _birefnet.to("cuda").half().eval()
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"Loaded. VRAM: {vram:.2f} GB", file=sys.stderr)
    return _birefnet

def extract_region(image_pil, do_refine=True):
    """Extract foreground from a cropped region using BiRefNet."""
    image = image_pil.convert("RGB")
    orig_size = image.size

    w, h = image.size
    pad_w = ((w + 31) // 32) * 32
    pad_h = ((h + 31) // 32) * 32
    if pad_w != w or pad_h != h:
        padded = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
        padded.paste(image, (0, 0))
        proc_image = padded
    else:
        proc_image = image

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.406]),
    ])
    input_tensor = transform(proc_image).unsqueeze(0).to("cuda").half()

    model = get_birefnet()
    with torch.no_grad():
        outputs = model(input_tensor)
        output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        output = output.sigmoid()

    mask = output[0, 0, :h, :w].cpu().float().mul(255).numpy().astype(np.uint8)
    mask_pil = Image.fromarray(mask, mode="L")

    if mask_pil.size != orig_size:
        mask_pil = mask_pil.resize(orig_size, Image.LANCZOS)

    torch.cuda.empty_cache()

    if do_refine:
        try:
            refined_fg = refine_foreground(image, mask_pil)
            result = refined_fg.convert("RGBA")
        except torch.cuda.OutOfMemoryError:
            result = image.convert("RGBA")
    else:
        result = image.convert("RGBA")

    result.putalpha(mask_pil.convert("L"))
    return result, mask_pil


def extract_figure_at_point(image_path, click_x, click_y):
    """Detect persons, find which one contains the click, extract with BiRefNet."""
    image = Image.open(image_path).convert("RGB")

    # Detect all persons
    boxes = detect_persons(image)
    if not boxes:
        return None, {"error": "No persons detected"}

    # Add padding to boxes (YOLO tight-crops; characters need room)
    PAD_RATIO = 0.1
    boxes_padded = []
    for x1, y1, x2, y2 in boxes:
        w = x2 - x1
        h = y2 - y1
        pad_w = int(w * PAD_RATIO)
        pad_h = int(h * PAD_RATIO)
        px1 = max(0, x1 - pad_w)
        py1 = max(0, y1 - pad_h)
        px2 = min(image.width, x2 + pad_w)
        py2 = min(image.height, y2 + pad_h)
        boxes_padded.append([px1, py1, px2, py2])

    # Find which box contains the click (prefer smallest = most specific)
    target_idx = None
    for i, (x1, y1, x2, y2) in enumerate(boxes_padded):
        if x1 <= click_x <= x2 and y1 <= click_y <= y2:
            if target_idx is None:
                target_idx = i
            else:
                curr_area = (boxes_padded[i][2]-boxes_padded[i][0]) * (boxes_padded[i][3]-boxes_padded[i][1])
                best_area = (boxes_padded[target_idx][2]-boxes_padded[target_idx][0]) * (boxes_padded[target_idx][3]-boxes_padded[target_idx][1])
                if curr_area < best_area:
                    target_idx = i

    if target_idx is None:
        return None, {"error": "Click wasn't inside a detected figure", "boxes": boxes_padded}

    # Crop to the detected region
    x1, y1, x2, y2 = boxes_padded[target_idx]
    crop = image.crop((x1, y1, x2, y2))

    # Extract with BiRefNet
    result, mask_pil = extract_region(crop, do_refine=True)

    # Crop to mask bbox
    bbox = mask_pil.getbbox()
    if bbox:
        result = result.crop(bbox)

    return result, {"box": [x1, y1, x2, y2], "all_boxes": boxes_padded}


if __name__ == "__main__":
    # Mode 1: detect — output JSON with boxes
    # Mode 2: extract — input image path + click coords, output RGBA PNG to stdout
    mode = sys.argv[1]

    if mode == "detect":
        image_path = sys.argv[2]
        image = Image.open(image_path).convert("RGB")
        boxes = detect_persons(image)
        print(json.dumps({"boxes": boxes}))

    elif mode == "extract":
        image_path = sys.argv[2]
        click_x = int(sys.argv[3])
        click_y = int(sys.argv[4])

        result, info = extract_figure_at_point(image_path, click_x, click_y)

        if result is None:
            print(json.dumps(info), file=sys.stderr)
            sys.exit(1)

        # Write RGBA PNG to stdout
        result.save(sys.stdout.buffer, "PNG")
