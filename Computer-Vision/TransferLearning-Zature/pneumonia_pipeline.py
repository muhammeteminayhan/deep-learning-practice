import argparse
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image, ImageDraw
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets as tv_datasets
from torchvision import models, transforms
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Pneumonia tespiti için transfer learning pipeline")
    parser.add_argument("--epochs", type=int, default=3, help="Eğitim epoch sayısı")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Öğrenme hızı")
    parser.add_argument(
        "--dataset",
        type=str,
        default="hf-vision/chest-xray-pneumonia",
        help="Hugging Face dataset id (örn. hf-vision/chest-xray-pneumonia)",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Giriş görüntü boyutu (kare)")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="chest_xray/chest_xray",
        help="Yerel ImageFolder kökü (train/val/test alt klasörleri ile). Yoksa HF dataset indirilir.",
    )
    return parser.parse_args()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(img_size: int):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train, eval_tf


def attach_transform(split, tfm):
    def _apply(example):
        return {"pixel_values": tfm(example["image"].convert("RGB")), "label": example["label"]}

    split.set_transform(_apply)
    return split


def make_loaders(ds_dict, batch):
    num_workers = 0 if os.name == "nt" else 2  # Windows için güvenli ayar
    return {k: DataLoader(v, batch_size=batch, shuffle=(k == "train"), num_workers=num_workers) for k, v in ds_dict.items()}


def build_model(num_classes: int, device):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def run_epoch(loader, model, criterion, optimizer, device, train: bool):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, leave=False):
            if isinstance(batch, dict):
                x = batch["pixel_values"]
                y = batch["label"]
            else:
                x, y = batch
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def evaluate(loader, model, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                x = batch["pixel_values"]
                y = batch["label"]
            else:
                x, y = batch
            x = x.to(device)
            y = y.to(device)
            out = model(x)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())
    return np.array(labels), np.array(preds)


def save_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Pnömoni Karışıklık Matrisi")
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_sample_image(ds, model, tfm, device, out_path):
    idx = random.randrange(len(ds))
    sample = ds[idx]
    if isinstance(sample, dict):  # HuggingFace dataset
        img = sample["image"].convert("RGB")
        label = sample["label"]
    else:  # ImageFolder tuple
        img, label = sample
    tensor = tfm(img).unsqueeze(0).to(device)
    with torch.no_grad():
        pred_label = model(tensor).argmax(1).item()
    return img, label, pred_label


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    train_tfm, eval_tfm = build_transforms(args.img_size)

    data_root = Path(args.data_dir)
    if data_root.exists():
        print(f"Yerel veri kullanılıyor: {data_root.resolve()}")
        train_ds = tv_datasets.ImageFolder(data_root / "train", transform=train_tfm)
        val_ds = tv_datasets.ImageFolder(data_root / "val", transform=eval_tfm)
        test_ds = tv_datasets.ImageFolder(data_root / "test", transform=eval_tfm)
        sample_pool = tv_datasets.ImageFolder(data_root / "test")  # transform yok, görselleme için
        class_names = train_ds.classes
        datasets_ready = {"train": train_ds, "val": val_ds, "test": test_ds}
    else:
        print(f"Hugging Face veri seti indiriliyor: {args.dataset}")
        raw = load_dataset(args.dataset)
        train_val = raw["train"].train_test_split(test_size=0.2, seed=42)
        datasets_ready = {
            "train": attach_transform(train_val["train"], train_tfm),
            "val": attach_transform(train_val["test"], eval_tfm),
            "test": attach_transform(raw["test"], eval_tfm),
        }
        sample_pool = raw["test"]
        class_names = ["Normal", "Pneumonia"]

    loaders = make_loaders(datasets_ready, args.batch)
    model = build_model(num_classes=len(class_names), device=device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(loaders["train"], model, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(loaders["val"], model, criterion, optimizer, device, train=False)
        print(f"Epoch {epoch}/{args.epochs} | train acc {tr_acc:.3f} loss {tr_loss:.4f} | val acc {va_acc:.3f} loss {va_loss:.4f}")

    y_true, y_pred = evaluate(loaders["test"], model, device)
    print("\nTest classification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    save_confusion_matrix(y_true, y_pred, class_names, out_dir / "confusion_matrix.png")
    img, label, pred_label = save_sample_image(sample_pool, model, eval_tfm, device, out_dir / "sample_prediction.png")
    tag = f"Gerçek: {class_names[label]} | Tahmin: {class_names[pred_label]}"
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (img.width, 30)], fill="black")
    draw.text((5, 5), tag, fill="white")
    img.save(out_dir / "sample_prediction.png")
    print(f"Görseller kaydedildi: {out_dir / 'confusion_matrix.png'} ve {out_dir / 'sample_prediction.png'}")


if __name__ == "__main__":
    main()
