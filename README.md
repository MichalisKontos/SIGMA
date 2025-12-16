# Traffic Sign Pipeline (CNN / ViT / U-Net / DAE)

This repository contains a pipeline for training and evaluating multiple deep-learning models for traffic sign classification and reconstruction:
- **CNN** classifier
- **ViT** (Vision Transformer) classifier
- **U-Net** reconstructor
- **DAE** (Denoising Autoencoder) reconstructor
- Optional **Gradio UI** for running the pipeline on your own images

---

## Quick Start

### 1) Install dependencies
Based on the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

(Recommended) Use a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
. ./venv/bin/activate
```

---

## Run Modes

### Launch the UI (Gradio)
Launch the UI to select your own images and run them through the pipeline:

```bash
python app_gradio.py
```

Then open the local URL shown in the terminal (typically `http://127.0.0.1:7860`).

This UI loads the pre-trained (by us) weights of each model.

---

### Train + Validate (Clean + Corrupted)

If you want to re-train each model from scratch:

Train all models on the **clean** dataset and validate on both **clean** and **corrupted** datasets:

```bash
python main.py
```

---

### Evaluate Only (Pretrained Weights)
Use pretrained/saved weights and run validation only (no training):

```bash
python main.py --eval
```

This will output the test accuracy of each model (through each pipeline) on the test set of clean and corrupted datasets.
---

## What each command does

- `python main.py`  
  Trains all models on the **clean** dataset, then evaluates/validates on:
  - clean validation/test split
  - corrupted validation/test split

- `python main.py --eval`  
  Skips training and loads existing/pretrained model weights to run evaluation only.

- `python app_gradio.py`  
  Starts an interactive UI where you can upload images and see:
  - CNN prediction
  - ViT prediction
  - Reconstruction via U-Net / DAE and then predictions on reconstructions

---

## Notes / Tips

- **Important**: If you are using a GPU, ensure your installed PyTorch build supports CUDA for your system.
- If evaluation fails due to missing weights, make sure pretrained checkpoints exist in the expected folder(s).

---
