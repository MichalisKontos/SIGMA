import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from utils import *
from models.models import *
from models.train_and_eval import *
from models import transformer

# Data
def build_eval_loader(root_split, img_size, batch_size, num_workers, mean, std, shuffle):
    tf_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    ds = ImageFolder(root=str(root_split), transform=tf_eval)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)

def load_classnames_from_labels_json(ds_root):
    p = ds_root / "labels.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    # keys are class names
    return list(d.keys())


def get_loaders(root, img_size, batch_size, num_workers):
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)

    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    ds_train = ImageFolder(root=str(root / "train"), transform=tf_train)
    ds_val   = ImageFolder(root=str(root / "val"), transform=tf_eval)
    ds_test  = ImageFolder(root=str(root / "test"), transform=tf_eval)

    # Ensure both datasets share the same class ordering (important!)
    # We enforce class_to_idx by reading labels.json if present
    classnames = load_classnames_from_labels_json(root)
    if classnames is not None:
        # Build desired mapping
        desired = {name: i for i, name in enumerate(classnames)}
        # Check that folders match
        for name in desired:
            if not (root / "train" / name).is_dir():
                raise RuntimeError(f"labels.json has class '{name}' but folder missing: {root/'train'/name}")
        # Patch mapping for each dataset
        for ds in [ds_train, ds_val, ds_test]:
            ds.class_to_idx = desired
            ds.classes = classnames

            # Rebuild samples/targets in that order
            new_samples = []
            for path, _ in ds.samples:
                cls = Path(path).parent.name
                new_samples.append((path, desired[cls]))
            ds.samples = new_samples
            ds.targets = [y for _, y in new_samples]

    loaders = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True),
        "val":   DataLoader(ds_val,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
        "test":  DataLoader(ds_test,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    }
    meta = {
        "num_classes": len(ds_train.classes),
        "classes": ds_train.classes,
        "mean": mean,
        "std": std,
    }
    return loaders, meta

def get_ae_loaders(root, img_size, batch_size, num_workers):
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    ds_train = ImageFolder(root=str(root / "train"), transform=tf)
    ds_val   = ImageFolder(root=str(root / "val"),   transform=tf)
    loaders = {
        "train": DataLoader(ds_train, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True),
        "val":   DataLoader(ds_val,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    }
    return loaders

def load_ckpt(model, ckpt_path, name):
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"[EVAL MODE] Missing checkpoint for {name}: {ckpt_path}\n"
            f"Run without --eval first to train and create it."
        )
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state["model_state"])
    return model

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_root", default="./dataset_clean", type=str)
    ap.add_argument("--corrupted_root", default="./dataset_corrupted", type=str)
    ap.add_argument("--models_dir", type=str, default="./models")
    ap.add_argument("--out_dir", type=str, default="./runs")

    ap.add_argument("--eval", action="store_true", help="If set: skip training and only load existing checkpoints to run evaluation.")

    ap.add_argument("--img_size", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--epochs_cls", type=int, default=25)
    ap.add_argument("--lr_cls", type=float, default=3e-4)
    ap.add_argument("--wd_cls", type=float, default=1e-4)

    ap.add_argument("--epochs_vit", type=int, default=50)
    ap.add_argument("--lr_vit", type=float, default=1e-3)

    ap.add_argument("--epochs_unet", type=int, default=100)
    ap.add_argument("--lr_ae", type=float, default=1e-3)

    ap.add_argument("--epochs_dae", type=int, default=50)
    ap.add_argument("--lr_dae", type=float, default=1e-3)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir= Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    clean_root = Path(args.clean_root)
    corr_root = Path(args.corrupted_root)

    # Load data
    clean_loaders, meta = get_loaders(clean_root, args.img_size, args.batch_size, args.num_workers)
    corr_loaders, _ = get_loaders(corr_root, args.img_size, args.batch_size, args.num_workers)
    num_classes = meta["num_classes"]
    mean, std = meta["mean"], meta["std"]

    print(f"Classes ({num_classes}): {meta['classes']}")

    # ------------------------------------------------------------
    # 1) Train CNN on CLEAN and evaluate
    # ------------------------------------------------------------
    print("\n=== (1) CNN trained on CLEAN ===")
    cnn_clean = OurCNN(num_classes=num_classes)
    clean_ckpt = models_dir / "cnn.pth"

    if not args.eval:
        _best_clean_val, _ = train_classifier(
            cnn_clean, clean_loaders["train"], clean_loaders["val"],
            device=device, epochs=args.epochs_cls, lr=args.lr_cls, weight_decay=args.wd_cls,
            out_path=clean_ckpt
        )

    cnn_clean = load_ckpt(cnn_clean, clean_ckpt, "cnn_trained_on_clean")
    clean_val_acc = evaluate_classifier(cnn_clean.to(device), clean_loaders["val"], device)
    clean_test_acc = evaluate_classifier(cnn_clean.to(device), clean_loaders["test"], device)
    print(f"[CLEAN CNN] val_acc={clean_val_acc:.2f}% | test_acc={clean_test_acc:.2f}%")


    # ------------------------------------------------------------
    # 2) Evaluate CLEAN-trained CNN on CORRUPTED
    # ------------------------------------------------------------
    print("\n=== (2) Eval CLEAN-trained CNN on CORRUPTED ===")
    corr_val_acc = evaluate_classifier(cnn_clean.to(device), corr_loaders["val"], device)
    corr_test_acc = evaluate_classifier(cnn_clean.to(device), corr_loaders["test"], device)
    print(f"[CLEAN->CORRUPTED] val_acc={corr_val_acc:.2f}% | test_acc={corr_test_acc:.2f}%")


    # ------------------------------------------------------------
    # 3) Train and Evaluate CLEAN-trained Transformer ViT on CLEAN and CORRUPTED
    # ------------------------------------------------------------
    print("\n=== (3) Eval Transformer ViT on CLEAN and CORRUPTED ===")
    vit = transformer.SimpleViT(num_classes=10)
    vit_ckpt = models_dir / "vitt.pth"
    if not args.eval:
        best_acc = -1
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(vit.parameters(), lr=args.lr_vit)
        for epoch in range(1, args.epochs_vit + 1):
            print(f"\nEpoch {epoch}/{args.epochs_vit}")
            train_loss = transformer.train_one_epoch(vit, clean_loaders["train"], loss_fn, optimizer, device)
            val_acc = transformer.evaluate(vit, clean_loaders["val"], device)
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Accuracy (CLEAN): {val_acc:.2f}%")
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(vit.state_dict(), vit_ckpt)
                print(f"Saved best model -> {vit_ckpt}")
    vit.load_state_dict(torch.load(vit_ckpt))
    val_clean_acc = transformer.evaluate(vit, clean_loaders["val"], device)
    test_clean_acc = transformer.evaluate(vit, clean_loaders["test"], device)
    val_corr_acc = transformer.evaluate(vit, corr_loaders["val"], device)
    test_corr_acc = transformer.evaluate(vit, corr_loaders["test"], device)
    print(f"[CLEAN→CLEAN] Val Acc = {val_clean_acc:.2f}% | Test Acc = {test_clean_acc:.2f}%")
    print(f"[CLEAN+CORRUPTED→CORRUPTED] Val Acc = {val_corr_acc:.2f}% | Test Acc = {test_corr_acc:.2f}%")

    # ------------------------------------------------------------
    # 4) Train classification-aware U-NET (no pairing) and eval
    # ------------------------------------------------------------
    print("\n=== (4) Train classification-aware U-NET ===")

    unet = UNet(base=32)
    unet_ckpt = models_dir / "unet.pth"

    # Build loaders specifically for prototype + identity (use EVAL transforms)
    clean_train_eval_loader = build_eval_loader(
        clean_root / "train", args.img_size, args.batch_size, args.num_workers, mean, std, shuffle=False
    )

    clean_id_loader = build_eval_loader(
        clean_root / "train", args.img_size, args.batch_size, args.num_workers, mean, std, shuffle=True
    )

    # Prototypes from CLEAN
    prototypes = compute_clean_class_prototypes(
        clf=cnn_clean.to(device),
        clean_train_eval_loader=clean_train_eval_loader,
        num_classes=num_classes,
        device=device
    )

    if not args.eval:
        _best_proxy, _ = train_unet_classification_aware(
            unet=unet,
            clf_clean=cnn_clean.to(device),
            corr_train_loader=corr_loaders["train"],   # your corrupted train loader (normalized)
            clean_id_loader=clean_id_loader,           # clean images for identity loss
            prototypes=prototypes,
            device=device,
            mean=mean, std=std,
            epochs=args.epochs_unet,
            lr=args.lr_ae,
            out_path=unet_ckpt,
            # try these weights first, then tune:
            w_ce=1.0, w_feat=0.2, w_id=0.3, w_tv=1e-4, w_change=0.05
        )

    unet.load_state_dict(torch.load(unet_ckpt, map_location="cpu")["model_state"])

    denoised_corr_val_acc = evaluate_classifier_with_unet(
        clf=cnn_clean.to(device),
        unet=unet.to(device),
        loader=corr_loaders["val"],
        device=device,
        mean=mean, std=std
    )
    denoised_corr_test_acc = evaluate_classifier_with_unet(
        clf=cnn_clean.to(device),
        unet=unet.to(device),
        loader=corr_loaders["test"],
        device=device,
        mean=mean, std=std
    )

    print(f"[CLEAN CNN on UNET-CLF(CORR)] val_acc={denoised_corr_val_acc:.2f}% | test_acc={denoised_corr_test_acc:.2f}%")

    denoised_corr_val_acc_vit = evaluate_classifier_with_unet(
        clf=vit.to(device),
        unet=unet.to(device),
        loader=corr_loaders["val"],
        device=device,
        mean=mean, std=std
    )
    denoised_corr_test_acc_vit = evaluate_classifier_with_unet(
        clf=vit.to(device),
        unet=unet.to(device),
        loader=corr_loaders["test"],
        device=device,
        mean=mean, std=std
    )

    print(f"[CLEAN ViT on UNET-CLF(CORR)] val_acc={denoised_corr_val_acc_vit:.2f}% | test_acc={denoised_corr_test_acc_vit:.2f}%")

    # ------------------------------------------------------------
    # 5) Train DENOISING AUTOENCODER (DAE): corrupted -> clean
    # ------------------------------------------------------------
    print("\n=== (5) Train DENOISING AUTOENCODER (DAE) ===")

    dae = ConvDenoisingAE(base=32)
    dae_ckpt = models_dir / "dae.pth"

    if not args.eval:
        _best_proxy, _ = train_ae_classification_aware(
            ae=dae,
            clf_clean=cnn_clean.to(device),
            corr_train_loader=corr_loaders["train"],
            clean_id_loader=clean_id_loader,
            prototypes=prototypes,
            device=device,
            mean=mean, std=std,
            epochs=args.epochs_unet,   # or add --epochs_dae
            lr=args.lr_ae,             # or add --lr_dae
            out_path=dae_ckpt,
            w_ce=0.2, w_feat=0.05, w_id=0.9, w_tv=5e-3, w_change=1.5
        )

    dae.load_state_dict(torch.load(dae_ckpt, map_location="cpu")["model_state"])

    # Evaluate: CLEAN-trained CNN on CORRUPTED after DAE restoration
    dae_val_acc = evaluate_classifier_with_ae(
        clf=cnn_clean.to(device),
        ae=dae,
        loader=corr_loaders["val"],
        device=device,
        mean=mean, std=std
    )
    dae_test_acc = evaluate_classifier_with_ae(
        clf=cnn_clean.to(device),
        ae=dae,
        loader=corr_loaders["test"],
        device=device,
        mean=mean, std=std
    )
    print(f"[CLEAN CNN on DAE(CORR)] val_acc={dae_val_acc:.2f}% | test_acc={dae_test_acc:.2f}%")
    
    dae_val_acc_vit = evaluate_classifier_with_ae(
        clf=vit.to(device),
        ae=dae,
        loader=corr_loaders["val"],
        device=device,
        mean=mean, std=std
    )
    dae_test_acc_vit = evaluate_classifier_with_ae(
        clf=vit.to(device),
        ae=dae,
        loader=corr_loaders["test"],
        device=device,
        mean=mean, std=std
    )
    print(f"[CLEAN ViT on DAE(CORR)] val_acc={dae_val_acc_vit:.2f}% | test_acc={dae_test_acc_vit:.2f}%")
    
    save_unet_side_by_side_examples(
        corr_loader=corr_loaders["val"],
        unet=unet,
        out_dir=out_dir / "unet_side_by_side",
        per_class=2,
        mean=mean,
        std=std,
        device=device,
    )

    save_ae_side_by_side_examples(
        corr_loader=corr_loaders["val"],
        ae=dae,
        out_dir=out_dir / "dae_side_by_side",
        per_class=2,
        mean=mean,
        std=std,
        device=device,
    )


if __name__ == "__main__":
    main()
