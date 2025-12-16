import json
from functools import lru_cache
from pathlib import Path
import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from models.models import *
from models.transformer import create_vit
from models import transformer

def load_ckpt_state(model, ckpt_path):
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"])
    else:
        model.load_state_dict(state)
    return model


def load_classnames(labels_json, classes_txt, num_classes):
    if labels_json is not None and labels_json.is_file():
        d = json.loads(labels_json.read_text(encoding="utf-8"))
        names = list(d.keys())
        if len(names) == num_classes:
            return names
    if classes_txt is not None and classes_txt.is_file():
        names = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(names) == num_classes:
            return names
    return [f"class_{i}" for i in range(num_classes)]


def pil_resize_to_square(img, size):
    return img.resize((size, size), resample=Image.BILINEAR)


def to_tensor01(pil_img):
    return transforms.ToTensor()(pil_img)


def top1_label(logits, class_names, unknown_prob, unknown_margin):
    probs = F.softmax(logits, dim=1)
    top2_prob, top2_idx = probs.topk(k=2, dim=1)
    p1 = float(top2_prob[0, 0])
    p2 = float(top2_prob[0, 1])
    i1 = int(top2_idx[0, 0])
    margin = p1 - p2
    if (p1 < unknown_prob) or (margin < unknown_margin):
        return "Unknown input"
    return class_names[i1]


@lru_cache(maxsize=4)
def load_models_cached(models_dir, num_classes, img_size, labels_json, classes_txt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    md = Path(models_dir)
    ckpt_cnn = md / "cnn.pth"
    ckpt_vit = md / "vitt.pth"
    ckpt_unet = md / "unet.pth"
    ckpt_dae = md / "dae.pth"

    class_names = load_classnames(
        labels_json=Path(labels_json) if labels_json else None,
        classes_txt=Path(classes_txt) if classes_txt else None,
        num_classes=num_classes,
    )

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    cnn = OurCNN(num_classes=num_classes)
    vit = create_vit(imaze_size=img_size, num_classes=num_classes, device=device)
    vit = transformer.SimpleViT(num_classes=10)
    unet = UNet(base=32)
    dae = ConvDenoisingAE(base=32)

    cnn = load_ckpt_state(cnn, ckpt_cnn).to(device).eval()

    vit_state = torch.load(ckpt_vit, map_location="cpu")
    vit.load_state_dict(vit_state)
    vit = vit.to(device).eval()

    unet = load_ckpt_state(unet, ckpt_unet).to(device).eval()
    dae = load_ckpt_state(dae, ckpt_dae).to(device).eval()

    return device, {"cnn": cnn, "vit": vit, "unet": unet, "dae": dae}, class_names, mean, std


@torch.no_grad()
def run_pipeline(img1, img2, img3, models_dir, img_size, num_classes, unknown_prob, unknown_margin, labels_json, classes_txt):
    if img1 is None or img2 is None or img3 is None:
        raise gr.Error("Please upload all 3 images.")

    device, models, class_names, mean, std = load_models_cached(
        models_dir=models_dir,
        num_classes=int(num_classes),
        img_size=int(img_size),
        labels_json=labels_json if labels_json else None,
        classes_txt=classes_txt if classes_txt else None,
    )

    def prep(pil_img: Image.Image):
        pil_img = pil_img.convert("RGB")
        pil_r = pil_resize_to_square(pil_img, int(img_size))
        x01 = to_tensor01(pil_r).unsqueeze(0).to(device)
        x_norm = (x01 - mean) / std
        return pil_r, x01, x_norm

    # Inputs
    pil1, x01_1, xN_1 = prep(img1)
    pil2, x01_2, xN_2 = prep(img2)
    pil3, x01_3, xN_3 = prep(img3)

    # Classify each input through CNN + ViT
    img1_cnn = models["cnn"](xN_1)
    img1_vit = models["vit"](xN_1)
    img2_cnn = models["cnn"](xN_2)
    img2_vit = models["vit"](xN_2)
    img3_cnn = models["cnn"](xN_3)
    img3_vit = models["vit"](xN_3)

    # Reconstruct ONLY image3 (UNet + DAE), then classify reconstructions
    xhat_unet_01 = models["unet"](x01_3).clamp(0.0, 1.0)
    xhat_dae_01  = models["dae"](x01_3).clamp(0.0, 1.0)

    xhat_unet_N = (xhat_unet_01 - mean) / std
    xhat_dae_N  = (xhat_dae_01  - mean) / std

    unet3_cnn = models["cnn"](xhat_unet_N)
    unet3_vit = models["vit"](xhat_unet_N)
    dae3_cnn  = models["cnn"](xhat_dae_N)
    dae3_vit  = models["vit"](xhat_dae_N)

    # Convert recons to PIL for display
    to_pil = transforms.ToPILImage()
    unet3 = to_pil(xhat_unet_01[0].detach().cpu())
    dae3  = to_pil(xhat_dae_01[0].detach().cpu())

    # Predictions
    preds = {
        "image1": {
            "cnn_input": top1_label(img1_cnn, class_names, float(unknown_prob), float(unknown_margin)),
            "vit_input": top1_label(img1_vit, class_names, float(unknown_prob), float(unknown_margin)),
        },
        "image2": {
            "cnn_input": top1_label(img2_cnn, class_names, float(unknown_prob), float(unknown_margin)),
            "vit_input": top1_label(img2_vit, class_names, float(unknown_prob), float(unknown_margin)),
        },
        "image3": {
            "cnn_input": top1_label(img3_cnn, class_names, float(unknown_prob), float(unknown_margin)),
            "vit_input": top1_label(img3_vit, class_names, float(unknown_prob), float(unknown_margin)),
            "cnn_unet_recon": top1_label(unet3_cnn, class_names, float(unknown_prob), float(unknown_margin)),
            "vit_unet_recon": top1_label(unet3_vit, class_names, float(unknown_prob), float(unknown_margin)),
            "cnn_dae_recon": top1_label(dae3_cnn, class_names, float(unknown_prob), float(unknown_margin)),
            "vit_dae_recon": top1_label(dae3_vit, class_names, float(unknown_prob), float(unknown_margin)),
        },
    }

    # Galleries
    inputs_gallery = [(pil1, "Image 1 (resized)"), (pil2, "Image 2 (resized)"), (pil3, "Image 3 (resized)")]
    recons3_gallery = [(unet3, "Image 3 - UNet recon"), (dae3, "Image 3 - DAE recon")]

    return inputs_gallery, recons3_gallery, preds


def build_ui():
    with gr.Blocks(title="CNN/ViT + UNet/DAE Demo") as demo:
        gr.Markdown(
            "# Traffic Sign Recognition and Reconstruction UI\n"
            "Upload **3 images**.\n\n"
            "- All 3 are classified with **CNN** and **ViT**.\n"
            "- Only **Image 3** is reconstructed with **UNet** and **DAE**, and the reconstructions are classified again."
        )

        with gr.Row():
            img1 = gr.Image(label="Image 1", type="pil")
            img2 = gr.Image(label="Image 2", type="pil")
            img3 = gr.Image(label="Image 3", type="pil")

        with gr.Accordion("Settings", open=False):
            models_dir = gr.Textbox(value="./models", label="models_dir (checkpoints folder)")
            img_size = gr.Number(value=64, precision=0, label="img_size (must match training)")
            num_classes = gr.Number(value=10, precision=0, label="num_classes")
            labels_json = gr.Textbox(value="./dataset_clean/labels.json", label="labels_json (optional)")
            print(labels_json)
            classes_txt = gr.Textbox(value="", label="classes_txt (optional)")
            unknown_prob = gr.Slider(0.0, 1.0, value=0.7, step=0.01, label="Unknown if top1 prob <")
            unknown_margin = gr.Slider(0.0, 1.0, value=0.15, step=0.01, label="Unknown if (top1-top2) margin <")

        run_btn = gr.Button("Run", variant="primary")

        gr.Markdown("## Inputs (resized)")
        inputs_gallery = gr.Gallery(label="Inputs", columns=3, rows=1, height=240, preview=True)

        gr.Markdown("## Reconstructions (Image 3 only)")
        recons3_gallery = gr.Gallery(label="Image 3 reconstructions", columns=2, rows=1, height=240, preview=True)

        gr.Markdown("## Predictions (class names)")
        preds_json = gr.JSON(label="Predictions")

        run_btn.click(
            fn=run_pipeline,
            inputs=[img1, img2, img3, models_dir, img_size, num_classes, unknown_prob, unknown_margin, labels_json, classes_txt],
            outputs=[inputs_gallery, recons3_gallery, preds_json],
        )

    return demo

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(theme=gr.themes.Soft())
