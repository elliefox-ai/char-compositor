#!/usr/bin/env python3
"""Single-image BiRefNet extraction with foreground refinement.

Called by the compositor server as a subprocess for best-quality cutouts.
Reads image from stdin, writes RGBA PNG to stdout.

Requires: torch, torchvision, transformers, numpy, Pillow (GPU recommended)
Model: ZhengPeng7/BiRefNet_dynamic (auto-downloads from HuggingFace)

Set HF_TOKEN environment variable if you need HuggingFace authentication.
"""

import sys
import os
import io
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import transformers

# --- Foreground refinement ---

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

# --- Model loading (cached) ---

_model = None

def get_model():
    global _model
    if _model is None:
        model_name = "ZhengPeng7/BiRefNet_dynamic"
        print(f"Loading {model_name}...", file=sys.stderr)
        _model = transformers.AutoModelForImageSegmentation.from_pretrained(
            model_name, trust_remote_code=True,
            token=os.environ.get("HF_TOKEN"),
        )
        _model.to("cuda").half().eval()
        vram = torch.cuda.memory_allocated() / 1024**3
        print(f"Loaded. VRAM: {vram:.2f} GB", file=sys.stderr)
    return _model

# --- Main extraction ---

def extract(image_pil, do_refine=True):
    image = image_pil.convert("RGB")
    orig_size = image.size  # (W, H)

    # Pad to 32-divisible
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

    model = get_model()
    with torch.no_grad():
        outputs = model(input_tensor)
        output = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        output = output.sigmoid()

    mask = output[0, 0, :h, :w].cpu().float().mul(255).numpy().astype(np.uint8)
    mask_pil = Image.fromarray(mask, mode="L")

    if (mask_pil.size != orig_size):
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

    # Crop to bbox
    bbox = mask_pil.getbbox()
    if bbox:
        result = result.crop(bbox)

    return result


if __name__ == "__main__":
    # Read image from stdin, write PNG to stdout
    input_data = sys.stdin.buffer.read()
    image = Image.open(io.BytesIO(input_data))
    result = extract(image, do_refine="--no-refine" not in sys.argv)
    result.save(sys.stdout.buffer, "PNG")
