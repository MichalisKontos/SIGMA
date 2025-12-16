from pathlib import Path
from typing import Optional, Tuple, Union
from collections import defaultdict
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import re
from models.models import *

def _to_pil(
    img: Union[torch.Tensor, Image.Image],
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None,
) -> Image.Image:
    """
    Convert a torch Tensor (C,H,W) or PIL Image to PIL (RGB).
    If mean/std are provided, assumes tensor is normalized and denormalizes first.
    Accepts tensor in shape (C,H,W) or (1,C,H,W).
    """
    if isinstance(img, Image.Image):
        return img.convert("RGB")

    if not torch.is_tensor(img):
        raise TypeError(f"Unsupported type: {type(img)}")

    x = img.detach().cpu()
    if x.dim() == 4:
        x = x[0]
    if x.dim() != 3 or x.size(0) not in (1, 3):
        raise ValueError(f"Expected tensor (C,H,W) with C=1 or 3, got {tuple(x.shape)}")

    if mean is not None and std is not None:
        m = torch.tensor(mean).view(-1, 1, 1)
        s = torch.tensor(std).view(-1, 1, 1)
        x = x * s + m

    x = x.clamp(0.0, 1.0)
    x = (x * 255.0).round().byte()

    if x.size(0) == 1:
        x = x.repeat(3, 1, 1)
    arr = x.permute(1, 2, 0).numpy()  # HWC
    return Image.fromarray(arr, mode="RGB")

def save_corrupted_next_to_clean(
    corrupted: Union[torch.Tensor, Image.Image],
    clean: Union[torch.Tensor, Image.Image],
    save_path: Union[str, Path],
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None,
    pad: int = 10,
    label_left: str = "corrupted",
    label_right: str = "clean",
    add_labels: bool = True,
) -> None:
    """
    Save a side-by-side image: [corrupted | clean]
    - If inputs are normalized tensors, pass mean/std to denormalize for visualization.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    im_c = _to_pil(corrupted, mean=mean, std=std)
    im_cl = _to_pil(clean, mean=mean, std=std)

    # Make same height by resizing clean to corrupted height (keeps aspect)
    if im_c.size[1] != im_cl.size[1]:
        target_h = im_c.size[1]
        w2 = int(round(im_cl.size[0] * (target_h / im_cl.size[1])))
        im_cl = im_cl.resize((w2, target_h), Image.BILINEAR)

    W = im_c.size[0] + pad + im_cl.size[0]
    H = max(im_c.size[1], im_cl.size[1])
    canvas = Image.new("RGB", (W, H), (0, 0, 0))
    canvas.paste(im_c, (0, 0))
    canvas.paste(im_cl, (im_c.size[0] + pad, 0))

    if add_labels:
        draw = ImageDraw.Draw(canvas)
        # Default font is fine; if you want nicer fonts, pass a TTF using ImageFont.truetype
        draw.text((5, 5), label_left, fill=(255, 255, 255))
        draw.text((im_c.size[0] + pad + 5, 5), label_right, fill=(255, 255, 255))

    canvas.save(str(save_path))

def save_ae_side_by_side_examples(corr_loader, ae, out_dir="debug_ae_pairs", per_class=1, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = getattr(getattr(corr_loader, "dataset", None), "classes", None)
    num_classes = len(class_names) if class_names is not None else None

    ae = ae.to(device).eval()
    pre = AEPrefilter(ae, mean, std).to(device)

    counts = defaultdict(int)
    total_saved = 0

    with torch.no_grad():
        for xb, yb in corr_loader:
            xb = xb.to(device, non_blocking=True)

            out = pre(xb)  # (xhat_norm, x01, xhat01)
            xb_hat_norm = out[0] if isinstance(out, (tuple, list)) else out
            out = pre(xb)  # (xhat_norm, x01, xhat01)
            xb_01      = out[1]  # [B,3,H,W] in [0,1]
            xb_hat_01  = out[2]  # [B,3,H,W] in [0,1]

            bsz = xb.size(0)
            for i in range(bsz):
                y = int(yb[i])
                if counts[y] >= per_class:
                    continue

                cname = class_names[y] if class_names is not None else f"class_{y}"
                cls_dir = out_dir / f"{y:02d}_{_slug(cname)}"
                cls_dir.mkdir(parents=True, exist_ok=True)

                save_path = cls_dir / f"ex_{counts[y]:03d}.png"

                # both are normalized tensors [3,H,W] -> saver will unnormalize for display
                save_corrupted_next_to_clean(
                    corrupted=xb[i].detach().cpu(),
                    clean=xb_hat_norm[i].detach().cpu(),
                    save_path=save_path,
                    mean=mean,
                    std=std,
                    label_left="corrupted",
                    label_right="ae_output",
                    add_labels=True,
                )

                counts[y] += 1
                total_saved += 1

            if num_classes is not None and all(counts[c] >= per_class for c in range(num_classes)):
                break

    print(f"Saved {total_saved} AE pairs to: {out_dir.resolve()}")

def save_unet_side_by_side_examples(corr_loader, unet, out_dir="debug_unet_pairs", per_class=1, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # class names if available (ImageFolder)
    class_names = getattr(getattr(corr_loader, "dataset", None), "classes", None)
    num_classes = len(class_names) if class_names is not None else None

    unet = unet.to(device).eval()
    pre = UNetPrefilter(unet, mean, std).to(device)

    counts = defaultdict(int)  # class_id -> saved_count
    total_saved = 0

    with torch.no_grad():
        for xb, yb in corr_loader:
            xb = xb.to(device, non_blocking=True)

            xb_hat_norm, _, _ = pre(xb)  # normalized output
            xb_norm = xb                 # normalized input

            bsz = xb.size(0)
            for i in range(bsz):
                y = int(yb[i])

                if counts[y] >= per_class:
                    continue

                cname = class_names[y] if class_names is not None else f"class_{y}"
                cls_dir = out_dir / f"{y:02d}_{_slug(cname)}"
                cls_dir.mkdir(parents=True, exist_ok=True)

                save_path = cls_dir / f"ex_{counts[y]:03d}.png"

                save_corrupted_next_to_clean(
                    corrupted=xb_norm[i].detach().cpu(),
                    clean=xb_hat_norm[i].detach().cpu(),
                    save_path=save_path,
                    mean=mean,
                    std=std,
                    label_left="corrupted",
                    label_right="unet_output",
                    add_labels=True
                )

                counts[y] += 1
                total_saved += 1

            # stop once we have enough for every class
            if num_classes is not None:
                if all(counts[c] >= per_class for c in range(num_classes)):
                    break

    print(f"Saved {total_saved} pairs to: {out_dir.resolve()}")

def _slug(s):
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", str(s)).strip("_")[:80]