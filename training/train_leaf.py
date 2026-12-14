"""Train LeafCNN using the combined manifest or an alternative binary HF dataset."""

import argparse
import csv
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import torch
from PIL import ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from training.utils import load_dataset
from backend.models.leaf_cnn import LeafCNN
from backend.preprocessing import leaf_transform
from backend.paths import DATA, ARTIFACTS


class LeafPresenceDataset(Dataset):
    def __init__(self, rows, training=False):
        self.rows = rows
        self.transform = leaf_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = ImageOps.exif_transpose(row["image"]).convert("RGB")
        return self.transform(image), float(row["label"])


def check_dataset(dataset):
    """Require explicit labels and preassigned independent splits."""
    seen_groups, seen_pixels = {}, {}
    for split in ["train", "validation", "test"]:
        rows = dataset[split]
        if not {"image", "label", "group_id"} <= set(rows.column_names):
            raise ValueError("Each split needs image, label and group_id columns.")
        if set(rows["label"]) != {0, 1}:
            raise ValueError("Every split needs both labels: 0 non_leaf and 1 leaf.")
        feature = rows.features["label"]
        if hasattr(feature, "names") and feature.names != ["non_leaf", "leaf"]:
            raise ValueError("ClassLabel order must be non_leaf, leaf.")
        for row in rows:
            group = row["group_id"]
            if not isinstance(group, str) or not group.strip():
                raise ValueError("Supply a stable nonempty group_id for each source leaf/scene.")
            image = ImageOps.exif_transpose(row["image"]).convert("RGB")
            digest = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            for table, key in [(seen_groups, group), (seen_pixels, digest)]:
                if key in table and table[key] != split:
                    raise ValueError("A group or identical image crosses dataset splits.")
                table[key] = split


@torch.inference_mode()
def evaluate_leaf(model, loader, device):
    model.eval()
    total_loss = 0.0
    leaf_loss = non_leaf_loss = 0.0
    tp = tn = fp = fn = 0
    for images, labels in loader:
        labels = labels.to(device, dtype=torch.float32)
        logits = model(images.to(device))
        losses = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        total_loss += losses.sum().item()
        leaf_loss += losses[labels == 1].sum().item()
        non_leaf_loss += losses[labels == 0].sum().item()
        predicted = logits >= 0  # sigmoid(logit) >= 0.5
        actual = labels == 1
        tp += (predicted & actual).sum().item()
        tn += (~predicted & ~actual).sum().item()
        fp += (predicted & ~actual).sum().item()
        fn += (~predicted & actual).sum().item()
    count = tp + tn + fp + fn
    return dict(loss=total_loss/count, accuracy=(tp+tn)/count,
                balanced_loss=0.5*(leaf_loss/max(tp+fn, 1) + non_leaf_loss/max(tn+fp, 1)),
                balanced_accuracy=0.5*(tp/max(tp+fn, 1) + tn/max(tn+fp, 1)),
                leaf_precision=tp/max(tp+fp, 1), leaf_recall=tp/max(tp+fn, 1),
                leaf_f1=2*tp/max(2*tp+fp+fn, 1),
                non_leaf_recall=tn/max(tn+fp, 1),
                confusion_matrix=[[tn, fp], [fn, tp]], threshold=0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA / "leaf_data_manifest.json")
    parser.add_argument("--dataset", help="Optional alternative binary Hugging Face dataset ID")
    parser.add_argument("--revision", help="Immutable revision, required with --dataset")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset:
        if not args.revision:
            parser.error("--dataset requires --revision")
        dataset = load_dataset(args.dataset, revision=args.revision)
        dataset_reference = dict(dataset=args.dataset, revision=args.revision)
    else:
        from training.prepare_leaf_data import load_combined_dataset
        if not args.manifest.exists():
            parser.error("Run python -m training.prepare_leaf_data to create the combined dataset.")
        dataset = load_combined_dataset(args.manifest)
        manifest_bytes = args.manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
        dataset_reference = dict(manifest=str(args.manifest.resolve()),
                                 manifest_sha256=sha256(manifest_bytes).hexdigest(),
                                 sources=manifest["sources"])
        if any(not r.get("reviewed", False) for r in manifest["images"]):
            print("NOTE: source-derived labels remain provisional; review errors before trusting scores.", flush=True)
    check_dataset(dataset)
    # Preserve the full collection, but draw roughly equal numbers of each class.
    # One training epoch is a balanced sample, not a pass over every stored image.
    labels = list(dataset["train"]["label"])
    counts = [labels.count(0), labels.count(1)]
    sampler = WeightedRandomSampler([1.0 / counts[label] for label in labels],
                                    num_samples=2 * min(counts), replacement=True)
    loaders = {
        split: DataLoader(LeafPresenceDataset(dataset[split], split == "train"),
                          batch_size=16, sampler=sampler if split == "train" else None,
                          pin_memory=device.type=="cuda")
        for split in ["train", "validation", "test"]
    }
    model = LeafCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=0.0001)
    folder = ARTIFACTS / "leaf" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    if not args.dataset:
        (folder / "dataset_manifest.json").write_bytes(manifest_bytes)
    print(f"Device: {device}; training labels: {counts}; sampled images/epoch: {len(sampler)}", flush=True)
    best_loss = float("inf")
    with (folder/"history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "leaf_recall", "non_leaf_recall", "balanced_val_loss", "balanced_accuracy"])
        for epoch in range(1, args.epochs+1):
            model.train()
            total_loss = 0.0
            for images, labels in loaders["train"]:
                images, labels = images.to(device), labels.to(device, dtype=torch.float32)
                optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(model(images), labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()*len(labels)
            metrics = evaluate_leaf(model, loaders["validation"], device)
            writer.writerow([epoch, total_loss/len(sampler), metrics["loss"],
                             metrics["accuracy"], metrics["leaf_recall"], metrics["non_leaf_recall"],
                             metrics["balanced_loss"], metrics["balanced_accuracy"]])
            file.flush()
            print(epoch, metrics, flush=True)
            if metrics["balanced_loss"] < best_loss:
                best_loss = metrics["balanced_loss"]
                torch.save(dict(architecture="LeafCNN", weights=model.state_dict(),
                                optimizer=optimizer.state_dict(), classes=["non_leaf","leaf"],
                                threshold=0.5, input_size=128, epoch=epoch, validation=metrics,
                                dataset_reference=dataset_reference,
                                sampling="inverse-frequency replacement, 2 * minority_count per epoch",
                                preprocessing="EXIF, RGB, bilinear resize 128, divide by 255",
                                lr=0.0003, weight_decay=0.0001, batch_size=16, seed=42),
                           folder/"best_model.pt")
    saved = torch.load(folder/"best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["weights"])
    metrics = evaluate_leaf(model, loaders["test"], device)
    (folder/"test.json").write_text(json.dumps(metrics, indent=2))
    print(folder, metrics)


if __name__ == "__main__":
    main()
